"""
Plant Disease Detection - Simple Web Demo (Streamlit)
------------------------------------------------------
A minimal UI so you can upload a leaf photo and see the prediction.
Great for a project demo/viva.

Run with:
    streamlit run app.py
"""

import json
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = "plant_disease_model.h5"
CLASS_INDEX_PATH = "class_indices.json"
IMG_HEIGHT = 128
IMG_WIDTH = 128


@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    with open(CLASS_INDEX_PATH, "r") as f:
        class_indices = json.load(f)
    return {v: k for k, v in class_indices.items()}


def preprocess(img: Image.Image):
    img = img.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)


st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.write("Upload a photo of a plant leaf to detect if it's healthy or diseased.")

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    model = load_trained_model()
    class_names = load_class_names()

    with st.spinner("Analyzing leaf..."):
        processed = preprocess(img)
        predictions = model.predict(processed)[0]
        top_index = int(np.argmax(predictions))
        confidence = float(predictions[top_index]) * 100
        predicted_class = class_names[top_index]

    st.success(f"**Prediction:** {predicted_class}")
    st.info(f"**Confidence:** {confidence:.2f}%")

    st.subheader("Top 3 possibilities")
    top3 = predictions.argsort()[-3:][::-1]
    for idx in top3:
        st.write(f"{class_names[idx]}: {predictions[idx] * 100:.2f}%")
