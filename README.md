# Plant Disease Detection using CNN (Minor Project)

A simple, easy-to-explain plant disease detection system built with a
Convolutional Neural Network (CNN) in Python (TensorFlow/Keras).

## How it works (in plain terms)

1. **Input**: A photo of a plant leaf.
2. **Preprocessing**: The image is resized (128x128) and normalized (pixel
   values scaled to 0–1).
3. **Feature extraction (CNN)**: Convolutional + pooling layers automatically
   learn visual patterns — spots, discoloration, lesions, texture changes —
   that distinguish healthy leaves from diseased ones.
4. **Classification**: Fully connected (Dense) layers use those learned
   features to output a probability for each disease class.
5. **Output**: The class with the highest probability is the prediction,
   e.g. `Tomato___Early_blight` or `Potato___healthy`.

## Project structure

```
plant_disease_detection/
├── dataset/
│   ├── train/
│   │   ├── Tomato___Early_blight/
│   │   ├── Tomato___healthy/
│   │   └── ...
│   └── val/
│       ├── Tomato___Early_blight/
│       ├── Tomato___healthy/
│       └── ...
├── train_model.py        # Builds and trains the CNN
├── predict.py             # Predicts disease for a single image (CLI)
├── app.py                  # Simple Streamlit web demo
├── requirements.txt
└── README.md
```

## Step 1: Get the dataset

Use the **PlantVillage dataset** (the standard dataset for this kind of
project) from Kaggle:
https://www.kaggle.com/datasets/emmarex/plantdisease

It contains ~54,000 leaf images across 38 classes (various crops × healthy/
diseased states).

Download it, then split it into `dataset/train/` and `dataset/val/` folders
(roughly 80% train, 20% val), keeping the class-per-folder structure as shown
above. A quick way to do the split:

```python
import splitfolders  # pip install split-folders
splitfolders.ratio("PlantVillage", output="dataset", ratio=(0.8, 0.2))
```
(This produces `dataset/train` and `dataset/val` automatically.)

## Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

## Step 3: Train the model

```bash
python train_model.py
```

This will:
- Load and augment the training images
- Train a CNN for up to 20 epochs (with early stopping)
- Save the trained model as `plant_disease_model.h5`
- Save the class name mapping as `class_indices.json`
- Save an accuracy/loss chart as `training_history.png`

Training time depends on your hardware — a GPU is strongly recommended.
On CPU it will be much slower; you can reduce `EPOCHS` or use a smaller
subset of classes/images for a quicker minor-project demo.

## Step 4: Predict on a new image

```bash
python predict.py path/to/leaf_photo.jpg
```

## Step 5 (optional): Run the web demo

```bash
streamlit run app.py
```

Upload any leaf photo in the browser and see the prediction live — good for
a project viva/demo.

## Model architecture (summary)

```
Input (128x128x3)
 → Conv2D(32) + MaxPool
 → Conv2D(64) + MaxPool
 → Conv2D(128) + MaxPool
 → Conv2D(128) + MaxPool
 → Flatten
 → Dense(256) + Dropout(0.5)
 → Dense(num_classes, softmax)
```

This is a standard, easy-to-explain CNN — good for a viva, since each layer
has a simple justification (Conv/Pool layers extract visual features,
Dropout prevents overfitting, Softmax gives class probabilities).

## Possible extensions (if you want to go further)

- **Transfer learning**: Swap the CNN for a pretrained model like
  MobileNetV2 or ResNet50 (`tf.keras.applications`) for higher accuracy
  with less training data.
- **Grad-CAM visualization**: Show *which part* of the leaf the model
  focused on — great for the report/demo.
- **Mobile deployment**: Convert to TensorFlow Lite (`tf.lite.TFLiteConverter`)
  for a phone app.
- **Severity estimation**: Add a regression head to estimate how severe
  the infection is, not just which disease it is.

## Notes for your report

- **Problem statement**: Manual identification of plant diseases is slow
  and error-prone; farmers need an accessible, fast, image-based tool.
- **Approach**: Supervised image classification using a CNN, trained on
  labeled leaf images (PlantVillage dataset).
- **Evaluation metrics**: Accuracy, and optionally precision/recall/F1
  per class (use `sklearn.metrics.classification_report` on the validation
  set for this).
- **Tools used**: Python, TensorFlow/Keras, NumPy, Matplotlib, Streamlit.
