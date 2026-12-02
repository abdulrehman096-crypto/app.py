import tempfile
import time
from collections import defaultdict, deque
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="AI Desk Activity Monitor", layout="wide")

POSE_MODEL_NAME = "yolo11n-pose.pt"
OBJ_MODEL_NAME = "yolo11n.pt"


@st.cache_resource
def load_models():
    pose_model = YOLO(POSE_MODEL_NAME)
    obj_model = YOLO(OBJ_MODEL_NAME)
    return pose_model, obj_model


def box_to_poly(xyxy):
    x1, y1, x2, y2 = xyxy
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def point_in_poly(pt, poly_pts):
    contour = np.array(poly_pts, dtype=np.int32)
    return cv2.pointPolygonTest(contour, pt, False) >= 0


def box_center(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def dist_point_to_box(pt, xyxy):
    px, py = pt
    x1, y1, x2, y2 = xyxy
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return np.hypot(dx, dy)


def smooth_state(history_deque):
    if not history_deque:
        return "NOT AVAILABLE"
    counts = defaultdict(int)
    for state in history_deque:
        counts[state] += 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def region_motion_score(prev_gray, curr_gray, box):
    if prev_gray is None or curr_gray is None:
        return 0.0
    h, w = curr_gray.shape[:2]
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w, int(box[2]))
    y2 = min(h, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0

    diff = cv2.absdiff(prev_gray[y1:y2, x1:x2], curr_gray[y1:y2, x1:x2])
    _, thresh = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
    return float(np.mean(thresh)) * (100.0 / 255.0)


def check_hands_pulled_off(wrists, prev_wrists_for_id, zone, pull_dist_px, wrist_threshold):
    """
    Returns (pulled_off: bool, max_desk_dist: float)
    Detects if visible wrists are pulled away from the desk zone or retract quickly.
    """
    if not wrists:
        return False, 0.0

    z_poly = zone["poly"]
    z_box = zone["box"]

    outside_dists = []
    for wx, wy in wrists:
        if zone["is_full_frame"]:
            outside_dists.append(0.0)
        elif point_in_poly((wx, wy), z_poly):
            outside_dists.append(0.0)
        else:
            outside_dists.append(dist_point_to_box((wx, wy), z_box))

    max_outside_dist = max(outside_dists) if outside_dists else 0.0

    if not zone["is_full_frame"] and max_outside_dist >= pull_dist_px:
        return True, max_outside_dist

    if prev_wrists_for_id:
        for cur_w in wrists:
            prev_dists = [
                np.hypot(cur_w[0] - old_w[0], cur_w[1] - old_w[1])
                for old_w in prev_wrists_for_id
            ]
            if prev_dists and min(prev_dists) >= (wrist_threshold * 2.2):
                cur_out = 0.0 if zone["is_full_frame"] else dist_point_to_box(cur_w, z_box)
                if cur_out >= (pull_dist_px * 0.6) or zone["is_full_frame"]:
                    return True, max_outside_dist

    return False, max_outside_dist


def state_color_bgr(state):
    if state == "WORKING":
        return (0, 200, 0)       # Green
    if state == "NOT WORKING":
        return (0, 230, 230)     # Yellow
    if state in ("HANDS PULLED OFF", "PHONE USAGE"):
        return (0, 165, 255)     # Orange
    return (0, 0, 230)           # Red ("NOT AVAILABLE")


def state_badge(state):
    if state == "WORKING":
        return "🟢"
    if state == "NOT WORKING":
        return "🟡"
    if state in ("HANDS PULLED OFF", "PHONE USAGE"):
        return "🟠"
    return "🔴"


def main():
    st.title("AI Desk Activity Monitor")
    st.caption(
        "Detects desk zones, tracks people, and classifies WORKING, NOT WORKING, "
        "HANDS PULLED OFF, PHONE USAGE, or NOT AVAILABLE."
    )

    st.sidebar.header("Source & Tuning")
    source_mode = st.sidebar.radio(
        "Input Source",
        ["Upload Video", "Webcam (Local Only)", "Video / RTSP URL"],
    )

    video_path = None
    if source_mode == "Upload Video":
        uploaded_file = st.sidebar.file_uploader(
            "Upload an MP4/AVI/MOV video", type=["mp4", "avi", "mov", "mkv"]
        )
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            tfile.flush()
            video_path = tfile.name
    elif source_mode == "Webcam (Local Only)":
        cam_index = st.sidebar.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        video_path = int(cam_index)
    else:
        url_input = st.sidebar.text_input("Video File Path or RTSP Stream URL", value="")
        if url_input.strip():
            video_path = url_input.strip()

    motion_threshold = st.sidebar.slider("Motion Threshold", 0.5, 10.0, 2.2, 0.1)
    wrist_threshold = st.sidebar.slider("Wrist Movement Threshold", 0.5, 15.0, 3.5, 0.5)
    pull_dist_px = st.sidebar.slider("Hand Pull Distance (px)", 20, 250, 75, 5)
    phone_proximity = st.sidebar.slider("Phone Proximity (px)", 50, 300, 150, 10)
    desk_proximity = st.sidebar.slider("Desk Proximity (px)", 50, 300, 140, 10)
    history_len = st.sidebar.slider("Smoothing Window (frames)", 5, 45, 20, 1)
    absent_grace = st.sidebar.slider("Not Available Grace Period (sec)", 0.5, 10.0, 2.0, 0.5)
    frame_skip = st.sidebar.slider("Process Every Nth Frame (Speed)", 1, 5, 1, 1)

    col_btn1, col_btn2 = st.sidebar.columns(2)
    start_btn = col_btn1.button("Start", type="primary")
    stop_btn = col_btn2.button("Stop")

    if "running" not in st.session_state:
        st.session_state.running = False

    if start_btn:
        st.session_state.running = True
    if stop_btn:
        st.session_state.running = False

    video_col, stats_col = st.columns([2.3, 1])
    frame_placeholder = video_col.empty()
    status_placeholder = stats_col.empty()

    if not st.session_state.running:
        frame_placeholder.info("Choose a video source in the sidebar and click **Start**.")
        return

    if video_path is None:
        st.session_state.running = False
        frame_placeholder.warning("Please provide a valid video file, camera index, or stream URL first.")
        return

    with st.spinner("Loading YOLO pose & object models..."):
        pose_model, obj_model = load_models()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.session_state.running = False
        frame_placeholder.error(f"Could not open video source: {video_path}")
        return

    prev_gray = None
    prev_wrists = {}
    zone_histories = defaultdict(lambda: deque(maxlen=history_len))
    last_seen_time = defaultdict(lambda: time.time())
    zone_track_ids = {}
    frame_idx = 0

    try:
        while cap.isOpened() and st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                frame_placeholder.info("End of video stream reached.")
                st.session_state.running = False
                break

            frame_idx += 1
            if frame_skip > 1 and (frame_idx % frame_skip != 0):
                continue

            h, w = frame.shape[:2]
            now = time.time()
            curr_gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)

            pose_res = pose_model.track(frame, persist=True, verbose=False)[0]
            obj_res = obj_model.predict(frame, classes=[60, 67], verbose=False)[0]

            persons = []
            if pose_res.boxes is not None and len(pose_res.boxes) > 0:
                p_boxes = pose_res.boxes.xyxy.cpu().numpy()
                p_ids = (
                    pose_res.boxes.id.cpu().numpy().astype(int)
                    if pose_res.boxes.id is not None
                    else np.full(len(p_boxes), -1)
                )
                kpts = pose_res.keypoints.xy.cpu().numpy() if pose_res.keypoints is not None else None

                for idx, (box, tid) in enumerate(zip(p_boxes, p_ids)):
                    wrists = []
                    if kpts is not None and len(kpts[idx]) > 10:
                        for w_idx in (9, 10):
                            wx, wy = kpts[idx][w_idx]
                            if wx > 0 and wy > 0:
                                wrists.append((float(wx), float(wy)))

                    wrist_speed = 0.0
                    old_w_list = prev_wrists.get(tid, []) if tid != -1 else []
                    if old_w_list and wrists:
                        dists = [
                            np.hypot(cur_w[0] - old_w[0], cur_w[1] - old_w[1])
                            for cur_w in wrists
                            for old_w in old_w_list
                        ]
                        if dists:
                            wrist_speed = min(dists)

                    if tid != -1 and wrists:
                        prev_wrists[tid] = wrists

                    persons.append({
                        "box": box,
                        "id": tid,
                        "wrists": wrists,
                        "prev_wrists": old_w_list,
                        "wrist_speed": wrist_speed,
                    })

            tables = []
            phones = []
            if obj_res.boxes is not None and len(obj_res.boxes) > 0:
                o_boxes = obj_res.boxes.xyxy.cpu().numpy()
                o_cls = obj_res.boxes.cls.cpu().numpy().astype(int)
                for box, cid in zip(o_boxes, o_cls):
                    if cid == 60:
                        tables.append({"box": box, "poly": box_to_poly(box)})
                    elif cid == 67:
                        phones.append({"box": box, "center": box_center(box)})

            zones = [
                {
                    "name": f"Desk {idx + 1}",
                    "box": t["box"],
                    "poly": t["poly"],
                    "is_full_frame": False,
                }
                for idx, t in enumerate(tables)
            ]

            if not zones:
                full_box = np.array([0, 0, w, h], dtype=float)
                zones.append({
                    "name": "Area 1",
                    "box": full_box,
                    "poly": box_to_poly(full_box),
                    "is_full_frame": True,
                })

            used_person_indices = set()
            zone_statuses = []

            for z in zones:
                z_name = z["name"]
                z_box = z["box"]
                z_poly = z["poly"]

                if zone_histories[z_name].maxlen != history_len:
                    zone_histories[z_name] = deque(zone_histories[z_name], maxlen=history_len)

                matched_person = None
                for p_idx, p in enumerate(persons):
                    if p_idx in used_person_indices:
                        continue
                    if z["is_full_frame"]:
                        matched_person = p
                        used_person_indices.add(p_idx)
                        break

                    x1, y1, x2, y2 = p["box"]
                    anchor_pt = ((x1 + x2) / 2.0, y1 + 0.75 * (y2 - y1))
                    center_pt = box_center(p["box"])
                    if (
                        point_in_poly(anchor_pt, z_poly)
                        or point_in_poly(center_pt, z_poly)
                        or dist_point_to_box(center_pt, z_box) <= desk_proximity
                    ):
                        matched_person = p
                        used_person_indices.add(p_idx)
                        break

                debug_info = ""
                if matched_person is not None:
                    last_seen_time[z_name] = now
                    if matched_person["id"] != -1:
                        zone_track_ids[z_name] = matched_person["id"]

                    for wx, wy in matched_person["wrists"]:
                        cv2.circle(frame, (int(wx), int(wy)), 5, (255, 180, 0), -1)

                    using_phone = False
                    for ph in phones:
                        near_body = dist_point_to_box(ph["center"], matched_person["box"]) <= phone_proximity
                        near_wrist = any(
                            np.hypot(ph["center"][0] - wx, ph["center"][1] - wy) <= 90
                            for wx, wy in matched_person["wrists"]
                        )
                        if near_body or near_wrist:
                            using_phone = True
                            cv2.rectangle(
                                frame,
                                tuple(ph["box"][:2].astype(int)),
                                tuple(ph["box"][2:].astype(int)),
                                (0, 165, 255), 2
                            )
                            cv2.putText(
                                frame, "phone",
                                (int(ph["box"][0]), max(15, int(ph["box"][1]) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2
                            )

                    hands_pulled_off, pull_dist_val = check_hands_pulled_off(
                        matched_person["wrists"],
                        matched_person["prev_wrists"],
                        z,
                        pull_dist_px,
                        wrist_threshold,
                    )

                    p_motion = region_motion_score(prev_gray, curr_gray, matched_person["box"])
                    d_motion = 0.0 if z["is_full_frame"] else region_motion_score(prev_gray, curr_gray, z_box)
                    combined_motion = max(p_motion, d_motion)
                    actively_moving = (
                        combined_motion >= motion_threshold
                        or matched_person["wrist_speed"] >= wrist_threshold
                    )

                    if using_phone:
                        raw_state = "PHONE USAGE"
                    elif hands_pulled_off:
                        raw_state = "HANDS PULLED OFF"
                    elif actively_moving:
                        raw_state = "WORKING"
                    else:
                        raw_state = "NOT WORKING"

                    debug_info = (
                        f"m:{combined_motion:.1f} w:{matched_person['wrist_speed']:.1f} "
                        f"p:{pull_dist_val:.0f}"
                    )
                    zone_histories[z_name].append(raw_state)
                else:
                    if (now - last_seen_time[z_name]) >= absent_grace:
                        zone_histories[z_name].append("NOT AVAILABLE")

                state = smooth_state(zone_histories[z_name])
                display_id = zone_track_ids.get(z_name)
                label_prefix = f"ID {display_id}" if display_id is not None else z_name
                color = state_color_bgr(state)

                if not z["is_full_frame"]:
                    pts_arr = np.array(z_poly, dtype=np.int32)
                    cv2.polylines(frame, [pts_arr], isClosed=True, color=color, thickness=2)

                if matched_person is not None:
                    px1, py1, px2, py2 = matched_person["box"].astype(int)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
                    cv2.putText(
                        frame, f"{label_prefix} - {state} ({debug_info})",
                        (px1, max(20, py1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                    )
                elif not z["is_full_frame"]:
                    dx1, dy1, dx2, dy2 = z_box.astype(int)
                    cv2.putText(
                        frame, f"{z_name} - {state}",
                        (dx1 + 6, max(20, dy1 + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                    )

                zone_statuses.append((label_prefix, state, debug_info))

            prev_gray = curr_gray

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            working_count = sum(1 for _, st, _ in zone_statuses if st == "WORKING")
            alert_count = sum(1 for _, st, _ in zone_statuses if st != "WORKING")

            with status_placeholder.container():
                m1, m2 = st.columns(2)
                m1.metric("Working", working_count)
                m2.metric("Alerts / Idle / N/A", alert_count)
                st.markdown("### Live Zone Status")
                for lbl, st_val, dbg in zone_statuses:
                    badge = state_badge(st_val)
                    st.write(f"{badge} **{lbl}** — `{st_val}` {f'({dbg})' if dbg else ''}")

    finally:
        cap.release()


if __name__ == "__main__":
    main()
