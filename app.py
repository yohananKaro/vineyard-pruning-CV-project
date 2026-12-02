import streamlit as st
import cv2
import numpy as np
import json
import tempfile
import os
from pathlib import Path
from ultralytics import YOLO

REPO_URL = "https://github.com/yohananKaro/vineyard-pruning-CV-project"
DATASET_URL = "https://data.mendeley.com/datasets/n8cs4ns97p/2"  # original images (Univ. of Extremadura)
EXAMPLES_DIR = Path(__file__).parent / "examples"
IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".mp4", ".mov", ".avi"}

SPUR_CLS  = 2
TRUNK_CLS = 3

st.set_page_config(page_title="Vineyard Pruning Detection", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


def get_tip_and_angle(spur_mask, trunk_centroid):
    spur_pixels = np.argwhere(spur_mask > 0).astype(float)
    if len(spur_pixels) < 5:
        return None, None
    coords = spur_pixels[:, ::-1]
    mean = coords.mean(axis=0)
    centered = coords - mean
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    main_axis = eigenvectors[:, np.argmax(eigenvalues)]
    projections = centered @ main_axis
    tip_a = (mean + main_axis * projections.max()).astype(int)
    tip_b = (mean + main_axis * projections.min()).astype(int)
    dist_a = np.linalg.norm(tip_a - trunk_centroid)
    dist_b = np.linalg.norm(tip_b - trunk_centroid)
    tip = tuple(tip_a) if dist_a > dist_b else tuple(tip_b)
    axis_angle = np.degrees(np.arctan2(main_axis[1], main_axis[0]))
    cut_angle = (axis_angle + 90) % 180
    return tip, cut_angle


def list_examples(exts):
    if not EXAMPLES_DIR.is_dir():
        return []
    return sorted(p for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in exts)


def process_frame(img_bgr, model, conf=0.15):
    h, w = img_bgr.shape[:2]
    results = model.predict(img_bgr, conf=conf, iou=0.4, verbose=False)[0]

    trunk_mask = np.zeros((h, w), dtype=np.uint8)
    spur_list = []

    if results.masks is not None:
        for mask, cls in zip(results.masks.data, results.boxes.cls):
            cls = int(cls)
            m = cv2.resize(mask.cpu().numpy(), (w, h))
            m = (m > 0.5).astype(np.uint8)
            if cls == TRUNK_CLS:
                trunk_mask = cv2.bitwise_or(trunk_mask, m)
            elif cls == SPUR_CLS:
                spur_list.append(m)

    if trunk_mask.sum() > 0:
        trunk_centroid = np.argwhere(trunk_mask > 0)[:, ::-1].astype(float).mean(axis=0)
    else:
        trunk_centroid = np.array([w / 2, h / 2])

    output_img = img_bgr.copy()
    overlay = output_img.copy()
    overlay[trunk_mask > 0] = [0, 200, 0]
    output_img = cv2.addWeighted(output_img, 0.75, overlay, 0.25, 0)

    scale = max(h, w) / 640
    r = max(4, int(4 * scale))
    line_len = max(25, int(35 * scale))
    thickness = max(2, int(1.5 * scale))
    font_scale = max(0.5, 0.5 * scale)

    pruning_data = []
    for i, spur_mask in enumerate(spur_list):
        ov = output_img.copy()
        ov[spur_mask > 0] = [0, 140, 255]
        output_img = cv2.addWeighted(output_img, 0.75, ov, 0.25, 0)
        tip, cut_angle = get_tip_and_angle(spur_mask, trunk_centroid)
        if tip is None:
            continue
        cv2.circle(output_img, tip, r, (0, 0, 255), -1)
        rad = np.radians(cut_angle)
        dx, dy = int(line_len * np.cos(rad)), int(line_len * np.sin(rad))
        cv2.line(output_img, (tip[0]-dx, tip[1]-dy), (tip[0]+dx, tip[1]+dy), (255, 0, 0), thickness)
        cv2.putText(output_img, f"{cut_angle:.0f}", (tip[0]+r, tip[1]-r),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        pruning_data.append({
            "spur_id": i,
            "x": int(tip[0]),
            "y": int(tip[1]),
            "cut_angle_deg": round(float(cut_angle), 1)
        })

    out_rgb = cv2.cvtColor(output_img.astype(np.uint8), cv2.COLOR_BGR2RGB)
    detected_classes = [model.names[int(c)] for c in results.boxes.cls]
    return out_rgb, pruning_data, detected_classes


# --- UI ---
st.title("Vineyard Pruning Point Detection")
st.markdown(
    "Finds every **spur** on a vine, marks **where to cut** (red dot) and **at what angle** "
    "(blue line). Pick one of the example images or upload your own photo or video."
)

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection confidence", 0.05, 0.9, 0.15, 0.05,
                     help="Lower finds more spurs but adds false detections.")
    st.markdown(
        "**Legend**  \n"
        "🟩 trunk / cordon  \n"
        "🟧 spur  \n"
        "🔴 pruning point  \n"
        "🟦 cut direction (number = angle in degrees)"
    )
    st.divider()
    st.header("About")
    st.markdown(
        "YOLOv8s-seg instance segmentation + PCA geometry. "
        "Work in progress, accuracy is limited by the amount of labeled data."
    )
    links = [f"[Code and README]({REPO_URL})",
             f"[Training notebook]({REPO_URL}/blob/main/notebooks/vineyard_pruning_train.ipynb)"]
    if DATASET_URL:
        links.append(f"[Original dataset]({DATASET_URL})")
    st.markdown("  \n".join(links))

model = load_model()

tab_img, tab_vid = st.tabs(["Image", "Video"])

with tab_img:
    examples = list_examples(IMG_EXT)
    sources = (["Example image"] if examples else []) + ["Upload my own"]
    source = st.radio("Image source", sources, horizontal=True, key="img_source")

    img_bgr = None
    if source == "Example image":
        names = [p.name for p in examples]
        per_row = 4
        for r in range(0, len(examples), per_row):
            cols = st.columns(per_row)
            for col, p in zip(cols, examples[r:r + per_row]):
                col.image(str(p), caption=p.stem)
        choice = st.selectbox("Choose an example", names)
        img_bgr = cv2.imread(str(EXAMPLES_DIR / choice))
    else:
        uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
        if uploaded:
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is not None:
        with st.spinner("Detecting..."):
            out_rgb, data, detected = process_frame(img_bgr, model, conf)

        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Original")
        with col2:
            st.image(out_rgb, caption=f"Result: {len(data)} pruning points")

        counts = {n: detected.count(n) for n in sorted(set(detected))}
        st.caption("Detected objects: " + (", ".join(f"{n} × {c}" for n, c in counts.items()) or "none"))

        if data:
            json_str = json.dumps(data, indent=2, default=lambda x: int(x))
            st.download_button("Download JSON", json_str, "pruning_data.json", "application/json")
            with st.expander("View JSON"):
                st.code(json_str, language="json")
        else:
            st.warning("No spurs detected. Try lowering the confidence in the sidebar.")

with tab_vid:
    vid_examples = list_examples(VID_EXT)
    vid_path, tmp_in = None, None
    if vid_examples:
        vsrc = st.radio("Video source", ["Example video", "Upload my own"], horizontal=True, key="vid_source")
    else:
        vsrc = "Upload my own"
    if vsrc == "Example video":
        vchoice = st.selectbox("Choose an example", [p.name for p in vid_examples])
        if st.button("Run on this video"):
            vid_path = str(EXAMPLES_DIR / vchoice)
    else:
        uploaded_vid = st.file_uploader("Upload video", type=["mp4", "mov", "avi"])
        if uploaded_vid:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_vid.read())
            tfile.close()
            vid_path = tmp_in = tfile.name

    if vid_path:
        cap = cv2.VideoCapture(vid_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = tempfile.mktemp(suffix=".mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        all_data = []
        progress = st.progress(0, text="Processing video...")

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out_rgb, data, _ = process_frame(frame, model, conf)
            for d in data:
                d["frame_id"] = frame_id
            all_data.extend(data)
            writer.write(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
            frame_id += 1
            if total > 0:
                progress.progress(min(frame_id / total, 1.0), text=f"Frame {frame_id}/{total}")

        cap.release()
        writer.release()
        progress.empty()

        st.video(out_path)
        json_str = json.dumps(all_data, indent=2, default=lambda x: int(x))
        st.download_button("Download JSON", json_str, "pruning_data.json", "application/json")
        st.markdown(f"**{len(all_data)} pruning points across {frame_id} frames**")
        if tmp_in:
            os.unlink(tmp_in)
