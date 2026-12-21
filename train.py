
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from config import (
    CKPT_DIR,
    LOG_DIR,
    EPOCHS_P1,
    EPOCHS_P2,
)

from dataset import load_datasets

from model import (
    build_model,
    compile_phase1,
    compile_phase2,
    unfreeze_for_finetuning,
)


def make_callbacks(phase):

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CKPT_DIR / f"best_{phase}.keras"),
            save_best_only=True,
            monitor="val_loss",
            mode="min",
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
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

        tf.keras.callbacks.CSVLogger(
            str(LOG_DIR / f"{phase}_history.csv")
        ),
    ]


def evaluate_model(model, test_ds, class_names):

    print("\n========== FINAL TEST EVALUATION ==========")

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)

        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion Matrix:\n")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
        )
    )


def main():

    # GPU setup
    gpus = tf.config.list_physical_devices("GPU")

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("[train] GPU detected — mixed precision enabled")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")
        print("[train] CPU detected — using float32")

    # Load datasets
    print("\n[train] Loading datasets...")

    train_ds, val_ds, test_ds, class_names, class_weight = load_datasets()

    num_classes = len(class_names)

    # Phase 1
    print("\n========== PHASE 1: FROZEN BASE ==========")

    model = build_model(num_classes)
    model = compile_phase1(model)

    model.summary()

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P1,
        class_weight=class_weight,
        callbacks=make_callbacks("phase1"),
    )

    # Phase 2
    print("\n========== PHASE 2: FINE-TUNING ==========")

    model = unfreeze_for_finetuning(model)
    model = compile_phase2(model)

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_P2,
        class_weight=class_weight,
        callbacks=make_callbacks("phase2"),
    )

    # Select best phase checkpoint by validation loss
    best1 = tf.keras.models.load_model(
        str(CKPT_DIR / "best_phase1.keras")
    )

    best2 = tf.keras.models.load_model(
        str(CKPT_DIR / "best_phase2.keras")
    )

    loss1 = best1.evaluate(val_ds, verbose=0)[0]
    loss2 = best2.evaluate(val_ds, verbose=0)[0]

    if loss1 <= loss2:
        best_model = best1
        print("\n[train] Best model selected: Phase 1")
    else:
        best_model = best2
        print("\n[train] Best model selected: Phase 2")

    # Save selected model
    save_path = str(CKPT_DIR / "dog_skin_cnn_6class.keras")
    best_model.save(save_path)

    print("\n[train] Best model saved:", save_path)

    # Final test evaluation
    evaluate_model(best_model, test_ds, class_names)

    best_val_acc = max(
        max(history1.history["val_accuracy"]),
        max(history2.history["val_accuracy"]),
    )

    print(
        f"\n[train] Best recorded validation accuracy: "
        f"{best_val_acc * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
