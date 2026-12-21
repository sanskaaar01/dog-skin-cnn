
import numpy as np
import tensorflow as tf

from config import (
    TRAIN_DIR,
    VALID_DIR,
    TEST_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    SEED,
    CLASS_NAMES,
)


def build_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
        tf.keras.layers.RandomTranslation(0.08, 0.08),
    ], name="augmentation")


def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.efficientnet.preprocess_input(image)
    return image, label


def _load_split(directory, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory=str(directory),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
        shuffle=shuffle,
        seed=SEED,
    )


def load_datasets():

    raw_train = _load_split(TRAIN_DIR, True)
    raw_val = _load_split(VALID_DIR, False)
    raw_test = _load_split(TEST_DIR, False)

    class_names = CLASS_NAMES
    num_classes = len(class_names)

    print(f"\n[dataset] {num_classes} classes detected:")

    for i, name in enumerate(class_names):
        print(f"{i}: {name}")

    # Calculate class weights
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

    print("\n[dataset] Class distribution:")

    for i, name in enumerate(class_names):
        print(
            f"{name:<25} "
            f"Count: {label_counts[i]:<5} "
            f"Weight: {class_weight[i]:.3f}"
        )

    AUTOTUNE = tf.data.AUTOTUNE
    augment = build_augmentation()

    def augment_fn(x, y):
        x = augment(x, training=True)
        return x, y

    train_ds = (
        raw_train
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .map(augment_fn, num_parallel_calls=AUTOTUNE)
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
