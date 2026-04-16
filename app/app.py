import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import cv2

from preprocessing.hand_detector import detect_hand_region

st.set_page_config(page_title="Bharatanatyam Recognition System", layout="wide")

st.title("Bharatanatyam Recognition System")
st.caption("AI-based detection of Mudra, Navarasa, and Pose")

# -----------------------------
# Load models
# -----------------------------
mudra_model = tf.keras.models.load_model("models/mudra_model.h5")
navarasa_model = tf.keras.models.load_model("models/navarasa_model.h5")
pose_model = tf.keras.models.load_model("models/pose_model.h5")

# -----------------------------
# Load class names
# -----------------------------
with open("models/mudra_classes.json", "r") as f:
    mudra_classes = json.load(f)

with open("models/navarasa_classes.json", "r") as f:
    navarasa_classes = json.load(f)

try:
    with open("models/pose_classes.json", "r") as f:
        pose_classes = json.load(f)
except FileNotFoundError:
    pose_classes = sorted([
        d for d in os.listdir("dataset/pose")
        if os.path.isdir(os.path.join("dataset/pose", d))
    ])

# -----------------------------
# Helper functions
# -----------------------------
def clean_label(label: str) -> str:
    return label.replace("_", " ").title()

def predict_image(model, crop_bgr, class_names):
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        raise ValueError("Invalid crop passed to predict_image")

    crop_resized = cv2.resize(crop_bgr, (224, 224))
    crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(crop_rgb, axis=0) / 255.0

    prediction = model.predict(img_array, verbose=0)
    predicted_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    top3_idx = np.argsort(prediction[0])[-3:][::-1]
    top3 = [(class_names[i], float(prediction[0][i]) * 100) for i in top3_idx]

    return class_names[predicted_index], confidence, top3

def crop_for_mudra(image_bgr):
    return detect_hand_region(image_bgr)

def crop_for_navarasa(image_bgr):
    h, w, _ = image_bgr.shape
    return image_bgr[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)]

def crop_for_pose(image_bgr):
    h, w, _ = image_bgr.shape
    return image_bgr[int(h * 0.05):int(h * 0.95), int(w * 0.10):int(w * 0.90)]

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Instructions")
st.sidebar.info(
    "For best results:\n"
    "- Mudra Only → upload a hand-focused image\n"
    "- Navarasa Only → upload a face-focused image\n"
    "- Pose Only → upload a full-body image\n"
    "- All → upload a full dance image"
)

mode = st.radio(
    "Select prediction type",
    ["Mudra Only", "Navarasa Only", "Pose Only", "All"]
)

uploaded_file = st.file_uploader(
    "Upload a Bharatanatyam image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# Main app
# -----------------------------
if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(pil_img)
    image_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    mudra_crop = crop_for_mudra(image_bgr)
    navarasa_crop = crop_for_navarasa(image_bgr)
    pose_crop = crop_for_pose(image_bgr)

    with col2:
        st.success("Prediction Completed Successfully")

        if mode in ["Mudra Only", "All"]:
            mudra_label, mudra_conf, mudra_top3 = predict_image(
                mudra_model, mudra_crop, mudra_classes
            )

            st.markdown("## 🖐 Mudra Detection")
            st.write(f"**Prediction:** {clean_label(mudra_label)}")
            st.write(f"**Confidence:** {mudra_conf:.2f}%")
            st.progress(min(int(mudra_conf), 100))

            with st.expander("Top 3 Mudra Predictions"):
                for label, score in mudra_top3:
                    st.write(f"{clean_label(label)} → {score:.2f}%")

            st.markdown("---")

        if mode in ["Navarasa Only", "All"]:
            navarasa_label, navarasa_conf, navarasa_top3 = predict_image(
                navarasa_model, navarasa_crop, navarasa_classes
            )

            st.markdown("## 😊 Navarasa Detection")
            st.write(f"**Prediction:** {clean_label(navarasa_label)}")
            st.write(f"**Confidence:** {navarasa_conf:.2f}%")
            st.progress(min(int(navarasa_conf), 100))

            with st.expander("Top 3 Navarasa Predictions"):
                for label, score in navarasa_top3:
                    st.write(f"{clean_label(label)} → {score:.2f}%")

            st.markdown("---")

        if mode in ["Pose Only", "All"]:
            pose_label, pose_conf, pose_top3 = predict_image(
                pose_model, pose_crop, pose_classes
            )

            st.markdown("## 🧍 Pose Detection")
            st.write(f"**Prediction:** {clean_label(pose_label)}")
            st.write(f"**Confidence:** {pose_conf:.2f}%")
            st.progress(min(int(pose_conf), 100))

            with st.expander("Top 3 Pose Predictions"):
                for label, score in pose_top3:
                    st.write(f"{clean_label(label)} → {score:.2f}%")

    st.markdown("---")
    st.subheader("Model Input Preview")

    if mode == "Mudra Only":
        st.image(
            cv2.cvtColor(mudra_crop, cv2.COLOR_BGR2RGB),
            caption="Mudra Crop",
            use_container_width=True
        )

    elif mode == "Navarasa Only":
        st.image(
            cv2.cvtColor(navarasa_crop, cv2.COLOR_BGR2RGB),
            caption="Navarasa Crop",
            use_container_width=True
        )

    elif mode == "Pose Only":
        st.image(
            cv2.cvtColor(pose_crop, cv2.COLOR_BGR2RGB),
            caption="Pose Crop",
            use_container_width=True
        )

    else:
        c1, c2, c3 = st.columns(3)

        with c1:
            st.image(
                cv2.cvtColor(mudra_crop, cv2.COLOR_BGR2RGB),
                caption="Mudra Crop",
                use_container_width=True
            )

        with c2:
            st.image(
                cv2.cvtColor(navarasa_crop, cv2.COLOR_BGR2RGB),
                caption="Navarasa Crop",
                use_container_width=True
            )

        with c3:
            st.image(
                cv2.cvtColor(pose_crop, cv2.COLOR_BGR2RGB),
                caption="Pose Crop",
                use_container_width=True
            )

else:
    st.warning("Upload an image to start prediction.")