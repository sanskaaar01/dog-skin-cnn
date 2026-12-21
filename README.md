# 🐕 Dog Skin Disease Classification Using Deep Learning

A deep learning project that classifies dog skin images into six categories using **Transfer Learning with EfficientNetB3** and TensorFlow.

The project includes a complete machine learning pipeline covering dataset preparation, image augmentation, model training, evaluation and an interactive Streamlit application.

## 🎯 Project Overview

Skin conditions in dogs can be difficult to identify from visual inspection alone. This project explores how deep learning can assist with image-based classification of common dog skin conditions.

The model predicts one of six categories:

1. Demodicosis
2. Dermatitis
3. Fungal Infections
4. Healthy
5. Hypersensitivity
6. Ringworm

**Note:** This is an experimental machine learning project, not a veterinary diagnostic tool. Predictions require professional veterinary confirmation.

## 🧠 Model Architecture

**EfficientNetB3 — Transfer Learning**

The model uses an ImageNet-pretrained EfficientNetB3 as its feature extraction backbone.

Custom classification head:

- Global Average Pooling
- Batch Normalization
- Dense layer (512 neurons, ReLU)
- Dropout (0.45)
- Dense layer (256 neurons, ReLU)
- Dropout (0.35)
- Softmax output (6 classes)

### Training Strategy

Two-phase training:

- **Phase 1:** Freeze the pretrained EfficientNetB3 backbone and train the classification head.
- **Phase 2:** Fine-tune selected backbone layers using a lower learning rate.

Additional techniques:
- Image augmentation
- Class-weight balancing
- L2 regularization
- Early stopping
- Learning-rate reduction on plateau

## 📊 Dataset

The working dataset contains six categories.

| Class | Images |
|---|---:|
| Demodicosis | 588 |
| Dermatitis | 397 |
| Fungal Infections | 1,373 |
| Healthy | 932 |
| Hypersensitivity | 1,023 |
| Ringworm | 717 |
| **Total** | **5,030** |

The cleaned dataset was split into:

- Training: 3,518 images
- Validation: 751 images
- Testing: 761 images

The dataset is not included in this repository.

## 📈 Preliminary Model Results

The first six-class training run produced the following results on the held-out test split:

| Metric | Result |
|---|---:|
| Test Accuracy | 88.44% |
| Macro F1-score | 88.09% |
| Weighted F1-score | 88.38% |
| Best Validation Accuracy | 89.08% |

### Class-wise F1-score

| Class | F1-score |
|---|---:|
| Demodicosis | 97.75% |
| Dermatitis | 81.97% |
| Fungal Infections | 83.98% |
| Healthy | 97.84% |
| Hypersensitivity | 92.79% |
| Ringworm | 74.18% |

These are preliminary results from the current dataset and split. They do not establish performance on independent clinical data. Dataset labelling quality and possible near-duplicate leakage require further investigation.

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- EfficientNetB3
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow

## 📁 Project Structure

```text
dog-skin-cnn/
│
├── app.py
├── config.py
├── dataset.py
├── model.py
├── train.py
├── predict.py
├── evaluate.py
├── prepare_6class_dataset.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

Clone the repository:

```bash
git clone https://github.com/sanskaaar01/dog-skin-cnn.git
cd dog-skin-cnn
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset in the expected local directory:

```text
data/Dog_Skin_Disease_6Class/
    train/
    valid/
    test/
```

Each split must contain the six class folders.

## 🚀 Train the Model

```bash
python train.py
```

The training pipeline performs both training phases, saves the best model and evaluates it on the test set.

## 🌐 Run the Streamlit Application

```bash
streamlit run app.py
```

The application provides an interface for uploading dog skin images and viewing model predictions.

A trained model checkpoint must be available at the path configured by the application.

## 🔮 Future Improvements

- Improve Ringworm classification performance.
- Investigate incorrect and ambiguous dataset labels.
- Perform near-duplicate-aware dataset splitting.
- Validate on an independent dataset.
- Improve prediction confidence calibration.
- Enhance the Streamlit user interface.
- Explore explainability using Grad-CAM.

## 👨‍💻 Author

**Sanskar Bhosle**

B.Tech Integrated – Data Science

GitHub: https://github.com/sanskaaar01

---

*Built as an applied deep learning project to explore computer vision and transfer learning in animal healthcare.*s