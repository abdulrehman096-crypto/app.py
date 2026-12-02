import time
from collections import defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_SOURCE = 0              # 0 = webcam (or video filename like "office.mp4")
POSE_MODEL_NAME = "yolo11n-pose.pt"
OBJ_MODEL_NAME = "yolo11n.pt"

# Tuning settings (adjust if needed based on your camera & lighting)
PHONE_PROXIMITY_PX = 150      # Max distance (px) from phone to person/wrists
DESK_PROXIMITY_PX = 140       # Max distance (px) from person to detected desk/table
MOTION_THRESHOLD = 2.2        # Higher = requires more movement to count as WORKING
WRIST_MOVE_THRESHOLD = 3.5    # Pixel movement of wrists between frames to count as active
STATE_HISTORY_LEN = 20        # Frames to smooth state label
ABSENT_GRACE_SEC = 2.0        # Seconds before marking empty desk as ABSENT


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
        return "ABSENT"
    counts = defaultdict(int)
    for state in history_deque:
        counts[state] += 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def region_motion_score(prev_gray, curr_gray, box):
    """Average pixel change inside a bounding box (ignores tiny camera noise)."""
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
    # Mask out tiny sensor noise (< 12 intensity change)
    _, thresh = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
    return float(np.mean(thresh)) * (100.0 / 255.0)


def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    pose_model = YOLO(POSE_MODEL_NAME)
    obj_model = YOLO(OBJ_MODEL_NAME)

    prev_gray = None
    prev_wrists = {}  # track_id -> (left_wrist, right_wrist)

    zone_histories = defaultdict(lambda: deque(maxlen=STATE_HISTORY_LEN))
    last_seen_time = defaultdict(lambda: time.time())
    zone_track_ids = {}
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        now = time.time()
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.GaussianBlur(curr_gray, (5, 5), 0)

        # 1. Pose + person tracking (COCO keypoints: 9 = left_wrist, 10 = right_wrist)
        pose_res = pose_model.track(frame, persist=True, verbose=False)[0]

        # 2. Detect tables/desks (60) and cell phones (67)
        obj_res = obj_model.predict(frame, classes=[60, 67], verbose=False)[0]

        persons = []
        if pose_res.boxes is not None and len(pose_res.boxes) > 0:
            p_boxes = pose_res.boxes.xyxy.cpu().numpy()
            p_ids = (
                pose_res.boxes.id.cpu().numpy().astype(int)
                if pose_res.boxes.id is not None
                else np.full(len(p_boxes), -1)
            )
            kpts = (
                pose_res.keypoints.xy.cpu().numpy()
                if pose_res.keypoints is not None
                else None
            )

            for idx, (box, tid) in enumerate(zip(p_boxes, p_ids)):
                wrists = []
                if kpts is not None and len(kpts[idx]) > 10:
                    for w_idx in (9, 10):
                        wx, wy = kpts[idx][w_idx]
                        if wx > 0 and wy > 0:
                            wrists.append((float(wx), float(wy)))

                wrist_speed = 0.0
                if tid != -1 and tid in prev_wrists and wrists:
                    dists = []
                    for cur_w in wrists:
                        for old_w in prev_wrists[tid]:
                            dists.append(np.hypot(cur_w[0] - old_w[0], cur_w[1] - old_w[1]))
                    if dists:
                        wrist_speed = min(dists)

                if tid != -1 and wrists:
                    prev_wrists[tid] = wrists

                persons.append({
                    "box": box,
                    "id": tid,
                    "wrists": wrists,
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

        zones = []
        for idx, t in enumerate(tables):
            zones.append({
                "name": f"Desk {idx + 1}",
                "box": t["box"],
                "poly": t["poly"],
                "is_full_frame": False,
            })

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
                    or dist_point_to_box(center_pt, z_box) <= DESK_PROXIMITY_PX
                ):
                    matched_person = p
                    used_person_indices.add(p_idx)
                    break

            debug_info = ""
            if matched_person is not None:
                last_seen_time[z_name] = now
                if matched_person["id"] != -1:
                    zone_track_ids[z_name] = matched_person["id"]

                # Check phone usage
                using_phone = False
                for ph in phones:
                    near_body = dist_point_to_box(ph["center"], matched_person["box"]) <= PHONE_PROXIMITY_PX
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

                # Check motion in person region + desk region + wrist movement
                p_motion = region_motion_score(prev_gray, curr_gray, matched_person["box"])
                d_motion = 0.0 if z["is_full_frame"] else region_motion_score(prev_gray, curr_gray, z_box)
                combined_motion = max(p_motion, d_motion)
                actively_moving = (
                    combined_motion >= MOTION_THRESHOLD
                    or matched_person["wrist_speed"] >= WRIST_MOVE_THRESHOLD
                )

                if using_phone:
                    raw_state = "PHONE USAGE"
                elif actively_moving:
                    raw_state = "WORKING"
                else:
                    raw_state = "NOT WORKING"

                debug_info = f"m:{combined_motion:.1f} w:{matched_person['wrist_speed']:.1f}"
                zone_histories[z_name].append(raw_state)
            else:
                if (now - last_seen_time[z_name]) >= ABSENT_GRACE_SEC:
                    zone_histories[z_name].append("ABSENT")

            state = smooth_state(zone_histories[z_name])
            display_id = zone_track_ids.get(z_name)
            label_prefix = f"ID {display_id}" if display_id is not None else z_name

            color = (0, 200, 0) if state == "WORKING" else (0, 0, 230)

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

            zone_statuses.append((label_prefix, state, color))

        prev_gray = curr_gray

        # Top-left HUD
        elapsed = now - start_time
        working_count = sum(1 for _, st, _ in zone_statuses if st == "WORKING")
        alert_count = sum(1 for _, st, _ in zone_statuses if st != "WORKING")

        panel_h = 75 + 24 * len(zone_statuses)
        cv2.rectangle(frame, (12, 12), (295, 12 + panel_h), (25, 25, 25), -1)
        cv2.putText(
            frame, "AI DESK ACTIVITY MONITOR", (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
        cv2.putText(
            frame, f"t = {elapsed:05.1f}s", (22, 54),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )

        y_cursor = 76
        for lbl, st, col in zone_statuses:
            cv2.circle(frame, (28, y_cursor - 4), 5, col, -1)
            cv2.putText(
                frame, f"{lbl} - {st}", (40, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1
            )
            y_cursor += 22

        cv2.putText(
            frame, f"Working: {working_count}  Alerts: {alert_count}",
            (22, y_cursor + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1
        )

        cv2.imshow("AI Desk Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()