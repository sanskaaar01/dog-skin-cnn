"""
evaluate.py — Full evaluation suite: metrics, confusion matrix, Grad-CAM, curves.

Usage
─────
    python evaluate.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from config import CKPT_DIR, PLOT_DIR, LOG_DIR, CLASS_NAMES, IMG_SIZE
from dataset import load_datasets


# ── Confusion matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm_arr = confusion_matrix(y_true, y_pred)
    labels = [c.replace(" ", "\n") for c in class_names]  # wrap long names

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Dog Skin Disease CNN", fontsize=14, pad=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()
    print(f"[eval] Confusion matrix → {save_path}")


# ── Training curves ───────────────────────────────────────────────────────────
def plot_history(phase: str, save_path):
    import pandas as pd
    csv = LOG_DIR / f"{phase}_history.csv"
    if not csv.exists():
        print(f"[eval] No history CSV for {phase} — skipping.")
        return

    df = pd.read_csv(csv)
    metrics_to_plot = [
        ("accuracy",  "val_accuracy",  "Accuracy"),
        ("loss",      "val_loss",      "Loss"),
        ("auc",       "val_auc",       "AUC"),
        ("precision", "val_precision", "Precision"),
        ("recall",    "val_recall",    "Recall"),
    ]
    # Keep only columns that exist in the CSV
    metrics_to_plot = [(m, vm, title)
                       for m, vm, title in metrics_to_plot
                       if m in df.columns and vm in df.columns]

    ncols = len(metrics_to_plot)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    for ax, (m, vm, title) in zip(axes, metrics_to_plot):
        ax.plot(df[m],  label="Train", linewidth=2)
        ax.plot(df[vm], label="Val",   linewidth=2, linestyle="--")
        ax.set_title(title, fontsize=13)
        ax.legend()
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    plt.suptitle(f"Training Curves — {phase}", fontsize=15, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eval] Training curves → {save_path}")


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
def make_gradcam_heatmap(model, img_array, last_conv_layer_name="top_conv"):
    """Return (heatmap ndarray, predicted_class_index)."""
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_out, predictions = grad_model(img_array, training=False)
        pred_index   = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads   = tape.gradient(class_channel, conv_out)
    pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index)


def overlay_gradcam(img_path, model, class_names, save_path, last_conv="top_conv"):
    from PIL import Image as PILImage
    img = PILImage.open(img_path).resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)

    preprocessed = tf.keras.applications.efficientnet.preprocess_input(
        img_array[np.newaxis, ...]
    )
    heatmap, pred_idx = make_gradcam_heatmap(model, preprocessed, last_conv)

    # Colorise heatmap
    heatmap_uint8 = np.uint8(255 * heatmap)
    jet_colors    = cm.get_cmap("jet")(np.arange(256))[:, :3]
    jet_heatmap   = jet_colors[heatmap_uint8]
    jet_heatmap   = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap   = jet_heatmap.resize(IMG_SIZE)
    jet_heatmap   = np.array(jet_heatmap, dtype=np.float32)

    superimposed = (jet_heatmap * 0.4 + img_array).clip(0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img);           axes[0].set_title("Original");        axes[0].axis("off")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(superimposed);  axes[2].set_title(f"Overlay → {class_names[pred_idx]}"); axes[2].axis("off")

    plt.suptitle("Grad-CAM Visualisation", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close()
    print(f"[eval] Grad-CAM → {save_path}")


# ── Full evaluation ───────────────────────────────────────────────────────────
def evaluate():
    model = tf.keras.models.load_model(str(CKPT_DIR / "dog_skin_cnn_final"))
    _, val_ds, test_ds, class_names, _ = load_datasets()

    # ── Validation set ────────────────────────────────────────────────────────
    print("\n[eval] ── Validation Set ──")
    val_results = model.evaluate(val_ds, verbose=1)
    for name, val in zip(model.metrics_names, val_results):
        print(f"  {name:<20s}: {val:.4f}")

    # ── Test set ──────────────────────────────────────────────────────────────
    print("\n[eval] ── Test Set ──")
    test_results = model.evaluate(test_ds, verbose=1)
    for name, val in zip(model.metrics_names, test_results):
        print(f"  {name:<20s}: {val:.4f}")

    # ── Predictions for classification report & confusion matrix ──────────────
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    print("\n[eval] Classification Report (Test Set):")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    plot_confusion_matrix(y_true, y_pred, class_names, PLOT_DIR / "confusion_matrix.png")
    plot_history("phase1", PLOT_DIR / "curves_phase1.png")
    plot_history("phase2", PLOT_DIR / "curves_phase2.png")


if __name__ == "__main__":
    evaluate()
