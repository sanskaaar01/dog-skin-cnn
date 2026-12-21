"""
predict.py — Single-image inference for the Dog Skin Disease model.

Usage
─────
    python predict.py --image path/to/dog_image.jpg
    python predict.py --image path/to/dog_image.jpg --gradcam
    python predict.py --image path/to/dog_image.jpg --topk 3
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import numpy as np
import tensorflow as tf
from PIL import Image

from config import CKPT_DIR, PLOT_DIR, IMG_SIZE, CLASS_NAMES, TREATMENT


# ── Model cache ───────────────────────────────────────────────────────────────
_model = None

def get_model() -> tf.keras.Model:
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(str(CKPT_DIR / "dog_skin_cnn_final"))
        print("[predict] Model loaded.")
    return _model


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_image(img_path: str) -> np.ndarray:
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    return arr[np.newaxis, ...]      # (1, 224, 224, 3)


# ── Predict ───────────────────────────────────────────────────────────────────
def predict(img_path: str, top_k: int = 4) -> list[dict]:
    """
    Returns a list of dicts sorted by descending confidence:
    [{"class": str, "confidence": float (0-100)}, ...]
    """
    model = get_model()
    img   = preprocess_image(img_path)
    probs = model.predict(img, verbose=0)[0]

    top_k = min(top_k, len(CLASS_NAMES))
    top_indices = probs.argsort()[-top_k:][::-1]
    results = [
        {"class": CLASS_NAMES[i], "confidence": float(probs[i] * 100)}
        for i in top_indices
    ]

    print(f"\n{'─'*60}")
    print(f"  Prediction for: {img_path}")
    print(f"{'─'*60}")
    for r in results:
        bar = "█" * int(r["confidence"] / 5)
        print(f"  {r['class']:<35s}  {r['confidence']:5.1f}%  {bar}")
    print(f"{'─'*60}")

    top_class = results[0]["class"]
    if top_class in TREATMENT:
        print(f"\n  💊 Treatment suggestion for '{top_class}':")
        print(f"  {TREATMENT[top_class]}\n")

    return results


# ── Predict + Grad-CAM ────────────────────────────────────────────────────────
def predict_with_gradcam(img_path: str):
    from evaluate import overlay_gradcam
    model = get_model()
    save_path = PLOT_DIR / "gradcam_prediction.png"
    overlay_gradcam(img_path, model, CLASS_NAMES, save_path)
    predict(img_path)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dog skin disease prediction")
    parser.add_argument("--image",   required=True,       help="Path to input image")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM overlay")
    parser.add_argument("--topk",    type=int, default=4, help="Number of top predictions")
    args = parser.parse_args()

    if args.gradcam:
        predict_with_gradcam(args.image)
    else:
        predict(args.image, top_k=args.topk)
