"""
dataset.py — Fast, augmented data pipeline for the Dog Skin Disease dataset.

The dataset is already split into train / valid / test directories, so we load
each split independently (no validation_split= argument needed).
Class-weight balancing is applied to handle any class imbalance.
"""
import numpy as np
import tensorflow as tf
from config import TRAIN_DIR, VALID_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE, SEED


# ── Augmentation layer ────────────────────────────────────────────────────────
def build_augmentation() -> tf.keras.Sequential:
    """Strong augmentation for skin-disease generalisation."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.20),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomBrightness(0.10),
        tf.keras.layers.RandomTranslation(0.10, 0.10),
    ], name="augmentation")


# ── EfficientNet preprocessing ─────────────────────────────────────────────────
def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.efficientnet.preprocess_input(image)
    return image, label


# ── Single-directory loader helper ────────────────────────────────────────────
def _load_split(directory, shuffle: bool) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        directory=str(directory),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=shuffle,
        seed=SEED,
    )


# ── Main loader ───────────────────────────────────────────────────────────────
def load_datasets():
    """
    Returns
    -------
    train_ds   : augmented, preprocessed tf.data pipeline
    val_ds     : preprocessed (no augmentation)
    test_ds    : preprocessed (no augmentation)
    class_names: list[str] in alphabetical order
    class_weight: dict {index: weight} for imbalanced training
    """
    raw_train = _load_split(TRAIN_DIR, shuffle=True)
    raw_val   = _load_split(VALID_DIR, shuffle=False)
    raw_test  = _load_split(TEST_DIR,  shuffle=False)

    class_names = raw_train.class_names
    num_classes = len(class_names)

    print(f"\n[dataset] {num_classes} classes detected:")
    for i, name in enumerate(class_names):
        print(f"  {i:2d}: {name}")

    # ── Class-weight balancing ────────────────────────────────────────────────
    label_counts = np.zeros(num_classes, dtype=np.int64)
    for _, labels in raw_train:
        indices = np.argmax(labels.numpy(), axis=1)
        for idx in indices:
            label_counts[idx] += 1

    total = label_counts.sum()
    class_weight = {
        i: total / (num_classes * max(cnt, 1))
        for i, cnt in enumerate(label_counts)
    }

    print("\n[dataset] Class distribution & weights:")
    print(f"  {'Class':<35s} {'Count':>6s}  {'Weight':>7s}")
    print(f"  {'-'*50}")
    for i, (name, cnt) in enumerate(zip(class_names, label_counts)):
        print(f"  {name:<35s} {cnt:>6d}  {class_weight[i]:>7.3f}")

    # ── Build fast pipelines ──────────────────────────────────────────────────
    AUTOTUNE = tf.data.AUTOTUNE
    augment  = build_augmentation()

    def augment_fn(x, y):
        x = tf.cast(x, tf.float32)
        x = augment(x, training=True)
        return x, y

    train_ds = (
        raw_train
        .map(preprocess,  num_parallel_calls=AUTOTUNE)
        .map(augment_fn,  num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        raw_val
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    test_ds = (
        raw_test
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, test_ds, class_names, class_weight
