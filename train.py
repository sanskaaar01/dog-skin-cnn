"""
train.py — Two-phase training for the Dog Skin Disease CNN.

Phase 1  Train the classification head only (EfficientNetB3 base frozen).
Phase 2  Fine-tune top layers of the base for extra performance.

Usage
─────
    python train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import tensorflow as tf
from config import (
    CKPT_DIR, LOG_DIR, PLOT_DIR,
    EPOCHS_P1, EPOCHS_P2,
)
from dataset import load_datasets
from model import build_model, compile_phase1, compile_phase2, unfreeze_for_finetuning


def make_callbacks(phase: str):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CKPT_DIR / f"best_{phase}"),
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(LOG_DIR / phase),
            histogram_freq=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(LOG_DIR / f"{phase}_history.csv"),
        ),
    ]


def main():
    # ── GPU / precision setup ─────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print(f"[train] GPU detected ({len(gpus)}) — mixed_float16 enabled")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")
        print("[train] No GPU — using float32 (CPU-safe)")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[train] Loading datasets...")
    train_ds, val_ds, test_ds, class_names, class_weight = load_datasets()
    num_classes = len(class_names)

    # ── Phase 1: Head-only training ───────────────────────────────────────────
    print(f"\n[train] ── Phase 1: head only ({EPOCHS_P1} epochs) ──")
    model = build_model(num_classes=num_classes)
    model = compile_phase1(model)
    model.summary(line_length=100)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P1,
        class_weight=class_weight,
        callbacks=make_callbacks("phase1"),
    )

    # ── Phase 2: Fine-tuning ──────────────────────────────────────────────────
    print(f"\n[train] ── Phase 2: fine-tuning ({EPOCHS_P2} epochs) ──")
    model = unfreeze_for_finetuning(model)
    model = compile_phase2(model)

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P2,
        class_weight=class_weight,
        callbacks=make_callbacks("phase2"),
    )

    # ── Save final model ──────────────────────────────────────────────────────
    save_path = str(CKPT_DIR / "dog_skin_cnn_final")
    model.save(save_path)
    print(f"\n[train] Model saved → {save_path}")

    # ── Quick test-set evaluation ─────────────────────────────────────────────
    print("\n[train] ── Test-set evaluation ──")
    test_results = model.evaluate(test_ds, verbose=1)
    for name, val in zip(model.metrics_names, test_results):
        print(f"  {name:<20s}: {val:.4f}")

    all_val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    print(f"\n[train] Best val accuracy across all phases: {max(all_val_acc)*100:.2f}%")


if __name__ == "__main__":
    main()
