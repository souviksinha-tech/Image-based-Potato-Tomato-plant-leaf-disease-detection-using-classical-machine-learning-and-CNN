# 🌿 Plant Disease Detection using CNN & Deep Learning
### Complete MCA Project Guide (Minor + Major)

---

## 📁 Project Structure

```
plant_disease_detection/
├── dataset_prep/
│   └── step1_download_dataset.py    ← Dataset download & split
├── model/
│   ├── step2_train_model.py         ← Full training script
│   ├── step3_gradcam.py             ← GradCAM explainability
│   └── saved/                       ← Trained models saved here
├── app/
│   ├── app.py                       ← Flask web application
│   ├── templates/
│   │   └── index.html               ← Frontend UI
│   └── static/
│       ├── uploads/                 ← User-uploaded images
│       └── gradcam/                 ← GradCAM overlay images
├── notebooks/
│   └── PlantDisease_Complete.ipynb  ← Full Jupyter walkthrough
├── data/
│   ├── color/                       ← Raw PlantVillage images
│   └── processed/                   ← train / val / test splits
└── requirements.txt
```

---

## 🚀 STEP-BY-STEP SETUP

### Step 0 — Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows

# Install dependencies
pip install -r requirements.txt
```

---

### Step 1 — Get the Dataset

#### Method A: Kaggle CLI (Fastest)
```bash
# 1. Create account at https://www.kaggle.com
# 2. Go to Account Settings → API → Create New Token
# 3. Download kaggle.json, place it at ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 4. Download dataset
pip install kaggle
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d data/
```

#### Method B: Manual Download
```
1. Visit: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
2. Click Download
3. Extract to: plant_disease_detection/data/color/
```

#### Method C: Google Drive (Pre-split, ~2GB)
```
Dataset mirrors available at:
  https://data.mendeley.com/datasets/tywbtsjrjv/1
```

#### After Download:
```bash
# Verify & split into train/val/test
python dataset_prep/step1_download_dataset.py
```

**Expected output:**
```
[OK] Dataset found!
     Classes   : 38
     Total imgs : 54305
[SPLITTING] 38 classes → train/val/test
  Apple___Apple_scab   → train:441 val:126 test:63
  ...
[DONE] Train: 38013 | Val: 10861 | Test: 5431
[DB] Disease info saved to data/processed/disease_info.json
```

---

### Step 2 — Train the Model

#### Option A: Minor Project (Custom CNN, ~2-3 hrs on CPU)
```bash
python model/step2_train_model.py --model custom_cnn --epochs 20
```

#### Option B: Recommended (MobileNetV2, ~1-2 hrs on GPU)
```bash
python model/step2_train_model.py --model mobilenet --epochs 25
```

#### Option C: Best Accuracy (EfficientNetB3, Major Project)
```bash
python model/step2_train_model.py --model efficientnet --epochs 30
```

#### Or use Jupyter Notebook (recommended for learning):
```bash
jupyter notebook notebooks/PlantDisease_Complete.ipynb
```

**Expected results:**

| Model | Test Accuracy | Parameters | File Size |
|-------|--------------|------------|-----------|
| Custom CNN | ~88-92% | ~8M | ~95 MB |
| MobileNetV2 | ~94-96% | ~4M | ~55 MB |
| EfficientNetB3 | ~96-98% | ~12M | ~160 MB |

---

### Step 3 — Run the Web App

```bash
# Move to app directory
cd app/

# Run Flask development server
python app.py
```

Open browser: **http://localhost:5000**

#### For production deployment:
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

### Step 4 — Test GradCAM Explainability

```bash
python model/step3_gradcam.py model/saved/mobilenet_best.h5 path/to/leaf.jpg
```

---

## 📊 Dataset Details

| Property | Value |
|----------|-------|
| Total images | 54,305 |
| Classes | 38 |
| Crops covered | 14 (tomato, potato, apple, corn, grape, etc.) |
| Image format | JPG, 256×256 px |
| Split used | 70% train / 20% val / 10% test |

### All 38 Classes:
```
Apple___Apple_scab          Apple___Black_rot
Apple___Cedar_apple_rust    Apple___healthy
Blueberry___healthy         Cherry___Powdery_mildew
Cherry___healthy            Corn___Cercospora_leaf_spot
Corn___Common_rust          Corn___Northern_Leaf_Blight
Corn___healthy              Grape___Black_rot
Grape___Esca_Black_Measles  Grape___Leaf_blight
Grape___healthy             Orange___Haunglongbing
Peach___Bacterial_spot      Peach___healthy
Pepper___Bacterial_spot     Pepper___healthy
Potato___Early_blight       Potato___Late_blight
Potato___healthy            Raspberry___healthy
Soybean___healthy           Squash___Powdery_mildew
Strawberry___Leaf_scorch    Strawberry___healthy
Tomato___Bacterial_spot     Tomato___Early_blight
Tomato___Late_blight        Tomato___Leaf_Mold
Tomato___Septoria_leaf_spot Tomato___Spider_mites
Tomato___Target_Spot        Tomato___Yellow_Leaf_Curl_Virus
Tomato___mosaic_virus       Tomato___healthy
```

---

## 🏗️ Model Architecture

### Minor Project: Custom CNN
```
Input (224×224×3)
    ↓
Conv2D(32) → BN → ReLU → Conv2D(32) → BN → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) → BN → ReLU → Conv2D(64) → BN → MaxPool → Dropout(0.25)
    ↓
Conv2D(128) → BN → ReLU → MaxPool → Dropout(0.25)
    ↓
Flatten → Dense(512) → Dropout(0.5) → Dense(38, softmax)
```

### Major Project: MobileNetV2 + Fine-tuning
```
Input (224×224×3)
    ↓
MobileNetV2 (ImageNet pretrained, 154 layers)
    ↓ [Phase 1: frozen | Phase 2: last 30 layers unfrozen]
GlobalAveragePooling2D
    ↓
Dense(512, relu) → BN → Dropout(0.4)
    ↓
Dense(256, relu) → Dropout(0.3)
    ↓
Dense(38, softmax)
```

---

## 🔬 How GradCAM Works (Major Project)

```
1. Forward pass → store final Conv layer output + model predictions
2. Compute gradient of predicted class score w.r.t. conv output
3. Global average pool gradients → importance weights (one per filter)
4. Weighted sum of conv feature maps → raw heatmap
5. Apply ReLU (keep only positive activations)
6. Resize & normalize → overlay on original image (jet colormap)
7. Hot (red) regions = disease-affected area detected by CNN
```

---

## 📱 Mobile Deployment (Major Project)

```python
# Convert trained model to TFLite for Android/iOS
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # 4× smaller
tflite_model = converter.convert()
with open('plant_disease.tflite', 'wb') as f:
    f.write(tflite_model)
```

Then use with React Native:
```bash
npm install @tensorflow/tfjs-react-native
```

---

## 📝 Project Report Outline

```
Chapter 1: Introduction
  1.1 Problem Statement
  1.2 Objectives
  1.3 Scope

Chapter 2: Literature Review
  2.1 Traditional disease detection methods
  2.2 CNN-based approaches
  2.3 Transfer learning in agriculture

Chapter 3: Methodology
  3.1 Dataset collection and preprocessing
  3.2 Model architecture
  3.3 Training strategy (two-phase fine-tuning)
  3.4 GradCAM explainability

Chapter 4: Implementation
  4.1 Tools and technologies
  4.2 Data augmentation
  4.3 Training procedure
  4.4 Web application

Chapter 5: Results & Discussion
  5.1 Accuracy comparison table
  5.2 Confusion matrix analysis
  5.3 GradCAM qualitative analysis
  5.4 Inference time benchmarks

Chapter 6: Conclusion & Future Work
  6.1 Achievements
  6.2 Limitations
  6.3 Future scope (IoT sensors, drone integration)
```

---

## ⚡ Quick Commands Summary

```bash
# 1. Setup
pip install -r requirements.txt

# 2. Download + split dataset
python dataset_prep/step1_download_dataset.py

# 3. Train model
python model/step2_train_model.py --model mobilenet --epochs 25

# 4. Run web app
cd app && python app.py

# 5. Open browser
open http://localhost:5000
```

---

## 🎓 Academic Info

- **Type**: MCA Minor & Major Project
- **Technologies**: Python, TensorFlow, Keras, OpenCV, Flask
- **Dataset**: PlantVillage (public domain, Kaggle)
- **References**:
  - Hughes et al. (2015). "An open access repository of images on plant health"
  - Mohanty et al. (2016). "Using deep learning for image-based plant disease detection"
  - Selvaraju et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks"
