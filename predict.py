"""
Plant Disease Detection - Prediction Script
------------------------------------------------
Loads the trained CNN model and predicts the disease class
for a single leaf image.

Usage:
    python predict.py path/to/leaf_image.jpg
"""

import sys
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "plant_disease_model.h5"
CLASS_INDEX_PATH = "class_indices.json"
IMG_HEIGHT = 128
IMG_WIDTH = 128


def load_class_names():
    with open(CLASS_INDEX_PATH, "r") as f:
        class_indices = json.load(f)
    # class_indices maps class_name -> index; we need the reverse
    return {v: k for k, v in class_indices.items()}


def predict_image(img_path):
    model = load_model(MODEL_PATH)
    class_names = load_class_names()

    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    predictions = model.predict(img_array)[0]
    top_index = int(np.argmax(predictions))
    confidence = float(predictions[top_index]) * 100

    predicted_class = class_names[top_index]

    print(f"\nPrediction: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%\n")

    # Show top-3 predictions for extra insight
    top3 = predictions.argsort()[-3:][::-1]
    print("Top 3 predictions:")
    for idx in top3:
        print(f"  {class_names[idx]:40s} {predictions[idx] * 100:.2f}%")

    return predicted_class, confidence


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    predict_image(sys.argv[1])
