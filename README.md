# 🐾 Dog Skin Disease CNN — EfficientNetB3 + Fine-Tuning

A deep-learning pipeline that classifies four canine skin conditions from photographs using transfer learning on **EfficientNetB3**.

## Classes
| # | Condition |
|---|-----------|
| 0 | Bacterial Dermatosis |
| 1 | Fungal Infection |
| 2 | Healthy |
| 3 | Hypersensitivity Dermatitis |

## Project Structure
```
dog_skin_cnn/
├── data/
│   └── Dog_Skin_Disease_Dataset/   ← extract the dataset zip here
│       ├── train/
│       │   ├── bacterial dermatosis/
│       │   ├── fungal infection/
│       │   ├── healthy/
│       │   └── hypersensitivity dermatitis/
│       ├── valid/  (same structure)
│       └── test/   (same structure)
├── outputs/
│   ├── checkpoints/    ← saved model weights
│   ├── logs/           ← TensorBoard + CSV logs
│   └── plots/          ← confusion matrix, training curves, Grad-CAM
├── config.py           ← all hyperparameters & paths
├── dataset.py          ← data loading, augmentation, class-weight balancing
├── model.py            ← EfficientNetB3 model builder (Phase 1 + Phase 2)
├── train.py            ← two-phase training loop
├── evaluate.py         ← metrics, confusion matrix, Grad-CAM
├── predict.py          ← single-image CLI inference
├── app.py              ← Streamlit web app
├── requirements.txt
└── README.md
```

## Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract the dataset
#    Place the contents of Dog_Skin_Disease_Dataset_v1i_folder.zip under:
#    dog_skin_cnn/data/Dog_Skin_Disease_Dataset/
#    (so that dog_skin_cnn/data/Dog_Skin_Disease_Dataset/train/ exists)
```

## Training
```bash
python train.py
```

Training runs two phases automatically:
- **Phase 1** (15 epochs) — frozen EfficientNetB3 base, trains the custom head only
- **Phase 2** (20 epochs) — unfreezes top layers of the base for fine-tuning

Monitor live with TensorBoard:
```bash
tensorboard --logdir outputs/logs
```

## Evaluation (test set)
```bash
python evaluate.py
```
Generates:
- Classification report (precision, recall, F1 per class)
- Confusion matrix PNG
- Training-curve plots (accuracy, loss, AUC, precision, recall)

## Single-image Inference
```bash
python predict.py --image path/to/dog_photo.jpg
python predict.py --image path/to/dog_photo.jpg --gradcam   # + Grad-CAM overlay
python predict.py --image path/to/dog_photo.jpg --topk 3
```

## Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

## Architecture
```
Input (224×224×3)
  └─ EfficientNetB3 (ImageNet, base frozen in Phase 1)
       └─ GlobalAveragePooling2D
            └─ BatchNormalization
                 └─ Dense 512 + Dropout 0.45
                      └─ Dense 256 + Dropout 0.35
                           └─ Dense 4 (softmax)
```

## Key Hyperparameters
| Parameter | Value |
|-----------|-------|
| Image size | 224 × 224 |
| Batch size | 32 |
| Phase 1 LR | 1e-3 |
| Phase 2 LR | 5e-5 |
| Phase 1 epochs | 15 |
| Phase 2 epochs | 20 |
| Unfreeze after layer | 200 |
| Class weighting | Auto-balanced |

> ⚠️ **Medical Disclaimer:** This tool is for research and educational purposes only.  
> Always consult a licensed veterinarian for diagnosis and treatment.
