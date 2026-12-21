"""
model.py — EfficientNetB3 with a custom classification head for dog skin disease.

Two-phase training strategy
────────────────────────────
Phase 1  Base frozen  → train only the custom head  (fast convergence)
Phase 2  Partial unfreeze → fine-tune top EfficientNet layers (extra accuracy)
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from config import IMG_SHAPE, NUM_CLASSES, UNFREEZE_AT


def build_model(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """Return Phase-1 model (frozen EfficientNetB3 base + custom head)."""

    # ── Base: EfficientNetB3 pretrained on ImageNet ───────────────────────────
    base = tf.keras.applications.EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SHAPE,
    )
    base.trainable = False      # Frozen for Phase 1

    # ── Custom classification head ────────────────────────────────────────────
    inputs = tf.keras.Input(shape=IMG_SHAPE)
    x = base(inputs, training=False)

    # Global average pooling + batch norm
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    # Dense stack with L2 regularisation + dropout
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.45)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.35)(x)

    # Output: 4 classes
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = Model(inputs, outputs, name="DogSkinCNN_EfficientNetB3")
    return model


def unfreeze_for_finetuning(model: tf.keras.Model) -> tf.keras.Model:
    """Unfreeze EfficientNetB3 layers above UNFREEZE_AT index for Phase 2."""
    base = model.get_layer("efficientnetb3")
    base.trainable = True

    # Keep early layers frozen — low-level detectors generalise across domains
    for layer in base.layers[:UNFREEZE_AT]:
        layer.trainable = False
    for layer in base.layers[UNFREEZE_AT:]:
        layer.trainable = True

    trainable = sum(1 for l in base.layers if l.trainable)
    print(f"[model] Fine-tuning: {trainable}/{len(base.layers)} base layers unfrozen")
    return model


def compile_phase1(model: tf.keras.Model) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def compile_phase2(model: tf.keras.Model) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model
