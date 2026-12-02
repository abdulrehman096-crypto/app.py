import os
import tempfile
import time
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Helmet Detection App", layout="wide")


@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)


def resize_max_width(frame_bgr: np.ndarray, max_w: int = 640) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= max_w:
        return frame_bgr
    scale = max_w / float(w)
    new_h = max(1, int(h * scale))
    return cv2.resize(frame_bgr, (max_w, new_h), interpolation=cv2.INTER_AREA)


def run_detection(model, image_bgr: np.ndarray, conf_thresh: float, imgsz: int = 640):
    results = model.predict(
        source=image_bgr,
        conf=conf_thresh,
        imgsz=imgsz,
        verbose=False,
    )[0]
    annotated = results.plot()

    counts = {}
    if results.boxes is not None and len(results.boxes) > 0:
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        for cid in cls_ids:
            label = results.names.get(cid, str(cid))
            counts[label] = counts.get(label, 0) + 1

    return annotated, counts


def main():
    st.title("Helmet Detection")
    st.caption("Smooth frame-resized detection for images, videos, and local webcams.")

    st.sidebar.header("Model & Detection Settings")

    default_model = "best.pt" if os.path.exists("best.pt") else "yolo11n.pt"
    model_source_mode = st.sidebar.radio(
        "Model Source",
        ["Local / Repo Model Path", "Upload .pt Weights File"],
    )

    model_path = None
    if model_source_mode == "Local / Repo Model Path":
        model_path = st.sidebar.text_input("Model File Path (.pt)", value=default_model).strip()
        if not model_path:
            st.warning("Enter a path to a `.pt` model file (e.g., `best.pt`).")
            return
    else:
        uploaded_weights = st.sidebar.file_uploader("Upload YOLO `.pt` model", type=["pt"])
        if uploaded_weights is not None:
            wfile = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
            wfile.write(uploaded_weights.read())
            wfile.flush()
            model_path = wfile.name
        else:
            st.info("Upload a trained helmet `.pt` model file in the sidebar to begin.")
            return

    conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.95, 0.50, 0.05)
    imgsz = st.sidebar.select_slider("Inference Resolution (px)", options=[416, 512, 640], value=512)
    max_display_w = st.sidebar.select_slider("Frame Width (px)", options=[480, 640, 800], value=640)

    st.sidebar.header("Input Source")
    input_mode = st.sidebar.radio(
        "Choose Input",
        ["Upload Image", "Upload Video", "Webcam (Local Only)"],
    )

    try:
        with st.spinner("Loading YOLO model..."):
            model = load_model(model_path)
    except Exception as exc:
        st.error(f"Could not load model from `{model_path}`: {exc}")
        return

    if input_mode == "Upload Image":
        uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded_img is not None:
            file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Unable to decode the uploaded image.")
                return

            img_resized = resize_max_width(img_bgr, max_w=max_display_w)
            annotated_bgr, counts = run_detection(model, img_resized, conf_thresh, imgsz=imgsz)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns([2.2, 1])
            with col1:
                st.image(annotated_rgb, caption="Detection Result", use_container_width=True)
            with col2:
                st.subheader("Detected Summary")
                st.metric("Total Detections", sum(counts.values()))
                if counts:
                    for label, qty in counts.items():
                        st.write(f"**{label}:** {qty}")
                else:
                    st.write("No detections above confidence threshold.")

    elif input_mode == "Upload Video":
        frame_skip = st.sidebar.slider("Skip Frames (1 = none, 2–4 = faster)", 1, 5, 2, 1)
        stats_every = st.sidebar.slider("Update Stats Every N Frames", 1, 20, 8, 1)
        uploaded_vid = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

        col_b1, col_b2 = st.sidebar.columns(2)
        start_vid = col_b1.button("Start", type="primary")
        stop_vid = col_b2.button("Stop")

        if "vid_running" not in st.session_state:
            st.session_state.vid_running = False
        if start_vid:
            st.session_state.vid_running = True
        if stop_vid:
            st.session_state.vid_running = False

        if uploaded_vid is None:
            st.info("Upload a video file to run helmet detection.")
            return

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())
        tfile.flush()

        video_slot = st.empty()
        stats_slot = st.empty()

        if st.session_state.vid_running:
            cap = cv2.VideoCapture(tfile.name)
            if not cap.isOpened():
                st.error("Could not open the uploaded video.")
                return

            raw_frame_idx = 0
            processed_idx = 0
            last_counts = {}
            last_fps = 0.0
            t_prev = time.perf_counter()

            try:
                while cap.isOpened() and st.session_state.vid_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.session_state.vid_running = False
                        st.info("Finished processing video.")
                        break

                    raw_frame_idx += 1
                    if frame_skip > 1 and (raw_frame_idx % frame_skip != 0):
                        continue

                    resized = resize_max_width(frame, max_w=max_display_w)
                    annotated_bgr, counts = run_detection(model, resized, conf_thresh, imgsz=imgsz)
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                    now = time.perf_counter()
                    dt = now - t_prev
                    t_prev = now
                    if dt > 0:
                        last_fps = 0.85 * last_fps + 0.15 * (1.0 / dt) if last_fps > 0 else (1.0 / dt)

                    video_slot.image(annotated_rgb, channels="RGB", use_container_width=True)
                    processed_idx += 1
                    last_counts = counts

                    if processed_idx == 1 or (processed_idx % stats_every == 0):
                        with stats_slot.container():
                            st.subheader("Live Stats")
                            c1, c2 = st.columns(2)
                            c1.metric("Detections", sum(last_counts.values()))
                            c2.metric("Approx FPS", f"{last_fps:.1f}")
                            for label, qty in last_counts.items():
                                st.write(f"**{label}:** {qty}")

                    time.sleep(0.005)
            finally:
                cap.release()

    else:  # Webcam (Local Only)
        cam_idx = st.sidebar.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        frame_skip = st.sidebar.slider("Skip Frames (Webcam)", 1, 5, 2, 1)
        col_c1, col_c2 = st.sidebar.columns(2)
        start_cam = col_c1.button("Start Camera", type="primary")
        stop_cam = col_c2.button("Stop Camera")

        if "cam_running" not in st.session_state:
            st.session_state.cam_running = False
        if start_cam:
            st.session_state.cam_running = True
        if stop_cam:
            st.session_state.cam_running = False

        video_slot = st.empty()
        if st.session_state.cam_running:
            cap = cv2.VideoCapture(int(cam_idx))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, max_display_w)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                st.error(f"Could not open camera index {cam_idx} (local webcams do not work on Streamlit Cloud).")
                st.session_state.cam_running = False
                return

            raw_idx = 0
            try:
                while cap.isOpened() and st.session_state.cam_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Failed to grab frame from camera.")
                        break

                    raw_idx += 1
                    if frame_skip > 1 and (raw_idx % frame_skip != 0):
                        continue

                    resized = resize_max_width(frame, max_w=max_display_w)
                    annotated_bgr, _ = run_detection(model, resized, conf_thresh, imgsz=imgsz)
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    video_slot.image(annotated_rgb, channels="RGB", use_container_width=True)
                    time.sleep(0.005)
            finally:
                cap.release()


if __name__ == "__main__":
    main()
