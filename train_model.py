"""
Plant Disease Detection - CNN Training Script
------------------------------------------------
A simple, easy-to-understand CNN model that classifies plant leaf images
as healthy or diseased (multi-class, one class per disease/plant type).

Expected dataset structure (this is the standard PlantVillage layout):

dataset/
    train/
        Tomato___Early_blight/
            img1.jpg
            img2.jpg
        Tomato___healthy/
            img1.jpg
        Potato___Late_blight/
            ...
    val/
        Tomato___Early_blight/
        Tomato___healthy/
        Potato___Late_blight/
        ...

You can download the PlantVillage dataset from Kaggle:
https://www.kaggle.com/datasets/emmarex/plantdisease

Just split it into train/ and val/ folders (80/20 split) with the
class-per-folder structure shown above, and place it at ./dataset/
"""

import os
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------------
# 1. CONFIGURATION
# -------------------------
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 20
DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
MODEL_SAVE_PATH = "plant_disease_model.h5"
CLASS_INDEX_PATH = "class_indices.json"


# -------------------------
# 2. DATA LOADING & AUGMENTATION
# -------------------------
def get_data_generators():
    """
    Creates train/validation data generators.
    Rescaling normalizes pixel values (0-255 -> 0-1).
    Augmentation (rotation, flip, zoom) helps the model generalize
    and reduces overfitting on a small dataset.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    return train_generator, val_generator


# -------------------------
# 3. BUILD THE CNN MODEL
# -------------------------
def build_model(num_classes):
    """
    A simple, standard CNN:
    Conv2D + MaxPooling blocks (feature extraction)
    -> Flatten -> Dense layers (classification)
    -> Dropout to reduce overfitting
    """
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# -------------------------
# 4. TRAIN
# -------------------------
def train():
    train_gen, val_gen = get_data_generators()
    num_classes = train_gen.num_classes
    print(f"Found {num_classes} classes: {train_gen.class_indices}")

    # Save class index mapping so predict.py can decode outputs later
    with open(CLASS_INDEX_PATH, "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    print(f"Class indices saved to {CLASS_INDEX_PATH}")

    plot_history(history)


# -------------------------
# 5. PLOT ACCURACY / LOSS
# -------------------------
def plot_history(history):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.legend(loc="lower right")
    plt.title("Training vs Validation Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.legend(loc="upper right")
    plt.title("Training vs Validation Loss")

    plt.tight_layout()
    plt.savefig("training_history.png")
    print("Training history plot saved to training_history.png")


if __name__ == "__main__":
    train()
