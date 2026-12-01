import tempfile
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# ---------- Page setup ----------
st.set_page_config(page_title="Fire & Smoke Detection", page_icon="🔥", layout="wide")
st.title("🔥 Fire & Smoke Detection")

# ---------- Load the model ONCE ----------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# ---------- Sidebar settings ----------
st.sidebar.header("⚙️ Settings")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
mode = st.sidebar.radio("Input type", ["Image", "Video"])

# ---------- IMAGE mode ----------
if mode == "Image":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        # uploaded file -> bytes -> OpenCV image
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        result = model(img, conf=conf, verbose=False)[0]

        left, right = st.columns(2)
        left.image(img, channels="BGR", caption="Original")
        right.image(result.plot(), channels="BGR", caption="Detections")

        if len(result.boxes) > 0:
            found = [f"{model.names[int(b.cls)]} ({float(b.conf):.2f})" for b in result.boxes]
            st.error("🚨 Detected: " + ", ".join(found))
        else:
            st.success("✅ No fire or smoke detected")

# ---------- VIDEO mode ----------

else:
    file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

    if file:
        # Save uploaded video temporarily
        tmp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        tmp.write(file.read())
        tmp.close()

        cap = cv2.VideoCapture(tmp.name)

        frame_box = st.empty()

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            result = model(
                frame,
                conf=conf,
                verbose=False
            )[0]

            frame_box.image(
                result.plot(),
                channels="BGR"
            )

        cap.release()

        st.success("✅ Video processing completed")