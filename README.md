# 🐾 PAWSCOPE — Canine Skin Explorer

**An AI-powered canine skin classification and educational platform built using Deep Learning, Computer Vision and Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.1-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-red?logo=streamlit)](https://streamlit.io/)
[![Model](https://img.shields.io/badge/Model-EfficientNetB3-green)](https://keras.io/api/applications/)

🌐 **Live Application:** https://dog-skin-cnn.streamlit.app

---

## 📌 Overview

PAWSCOPE is an experimental AI-powered canine skin exploration platform that combines deep learning image classification with an educational interface.

The application uses a fine-tuned **EfficientNetB3** model to classify dog skin photographs into six categories. It also provides educational content about canine body regions, skin anatomy and common skin conditions.

The project aims to demonstrate how computer vision and deep learning can be applied to animal health research through an accessible web application.

## ✨ Features

### 1. Interactive Body Explorer
- Explore six canine body regions.
- Learn about common skin and coat observations.
- Access educational information about different anatomical regions.

### 2. Skin Anatomy Explorer
- Explore the structure of canine skin.
- Learn about the epidermis and dermis.
- Understand hair follicles, sebaceous glands and blood vessels.
- View a simplified educational skin cross-section.

### 3. Skin Conditions Library

The application covers six classification categories:

| Category | Description |
|---|---|
| Demodicosis | Mite-associated skin condition |
| Dermatitis | Skin inflammation |
| Fungal Infections | Fungal skin conditions |
| Healthy | Healthy reference category |
| Hypersensitivity | Possible allergic skin reaction |
| Ringworm | Fungal skin infection |

### 4. AI Image Classification
- Upload JPG, JPEG or PNG photographs.
- Process images using TensorFlow.
- Generate predictions using the trained EfficientNetB3 model.
- Display the top model prediction.
- View classification scores across all six categories.
- Provide general educational guidance.

### 5. Model Insights
- Held-out test accuracy.
- Macro and weighted F1 scores.
- Class-wise performance visualisation.
- Model architecture and evaluation information.

---

## 🧠 Model Architecture

The project uses **EfficientNetB3** with ImageNet-pretrained weights and transfer learning.

The classification architecture includes:

1. EfficientNetB3 feature extraction.
2. Global Average Pooling.
3. Batch Normalisation.
4. Dense layers with ReLU activation.
5. L2 regularisation.
6. Dropout layers.
7. Six-class Softmax output layer.

### Model configuration

| Parameter | Configuration |
|---|---|
| Architecture | EfficientNetB3 |
| Input dimensions | 224 × 224 × 3 |
| Output classes | 6 |
| Batch size | 32 |
| Initial learning rate | 0.001 |
| Fine-tuning learning rate | 0.00005 |
| Optimiser | Adam |
| Loss function | Categorical Crossentropy |
| Training approach | Transfer Learning + Fine-tuning |

---

## 📊 Model Performance

The model was evaluated on a held-out test set of 761 images.

### Overall evaluation

| Metric | Result |
|---|---:|
| Test Accuracy | **88.44%** |
| Macro F1 Score | **0.8809** |
| Weighted F1 Score | **0.8838** |

### Class-wise F1 scores

| Classification Category | F1 Score |
|---|---:|
| Demodicosis | 0.9775 |
| Dermatitis | 0.8197 |
| Fungal Infections | 0.8398 |
| Healthy | 0.9784 |
| Hypersensitivity | 0.9279 |
| Ringworm | 0.7418 |

### Model observations

- Healthy and Demodicosis achieved the strongest F1 scores.
- Ringworm had the lowest F1 score.
- Confusion between Ringworm and Fungal Infections was an important area for improvement.

These results represent performance on the project's specific dataset split and should not be interpreted as evidence of clinical accuracy.

---

## 🗂️ Project Structure

```text
dog_skin_cnn/
│
├── app.py
├── config.py
├── dataset.py
├── model.py
├── train.py
├── evaluate.py
├── predict.py
│
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
├── outputs/
│   ├── checkpoints/
│   │   └── dog_skin_cnn_6class.h5
│   ├── logs/
│   └── plots/
│
└── data/
    └── Dog_Skin_Disease_6Class/
        ├── train/
        ├── valid/
        └── test/
```

**Note:** Dataset images and generated training outputs are not included in the public repository. The trained model is distributed through Git LFS.

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sanskaaar01/dog-skin-cnn.git
cd dog-skin-cnn
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Obtain the trained model

Ensure the Git LFS model file is downloaded:

```bash
git lfs install
git lfs pull
```

The model should be available at:

```text
outputs/checkpoints/dog_skin_cnn_6class.h5
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network implementation |
| EfficientNetB3 | Image feature extraction and classification |
| NumPy | Numerical operations |
| Pandas | Data handling and analysis |
| Scikit-learn | Model evaluation and metrics |
| Matplotlib | Visualisation |
| Pillow | Image processing |
| Streamlit | Interactive web application |
| Git & GitHub | Version control |
| Git LFS | Model file storage |
| Streamlit Community Cloud | Application deployment |

---

## 🚀 Deployment

The application is deployed using Streamlit Community Cloud.

**Live application:** https://dog-skin-cnn.streamlit.app

Deployment workflow:

1. Push application updates to GitHub.
2. Streamlit Community Cloud detects repository changes.
3. Dependencies are installed.
4. The trained model is loaded.
5. The application becomes available online.

The deployment environment uses Python 3.11 for compatibility with the TensorFlow 2.15.1 model environment.

---

## 🔬 Future Improvements

Potential improvements include:

- Grad-CAM visualisation for model interpretability.
- More extensive dataset cleaning and label verification.
- Improved performance on visually overlapping classes.
- External validation using independent datasets.
- Image quality assessment before classification.
- Model calibration and uncertainty estimation.
- Expanded canine dermatology reference library.
- More advanced interactive anatomical illustrations.

---

## ⚠️ Disclaimer

PAWSCOPE is an experimental educational and AI research project.

It is **not a veterinary diagnostic tool** and has not been clinically validated. Model predictions and scores must not be used to diagnose, treat or rule out medical conditions.

Always consult a qualified veterinarian for professional examination and treatment.

---

## 👨‍💻 Author

**Sanskar Bhosle**

B.Tech Integrated — Data Science

GitHub: https://github.com/sanskaaar01

LinkedIn: https://www.linkedin.com/in/sanskar-bhosle/

---

*Built with curiosity, computer vision and a passion for exploring real-world applications of AI.* 🐾