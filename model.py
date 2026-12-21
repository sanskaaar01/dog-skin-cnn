
import tensorflow as tf
from tensorflow.keras import layers, Model

from config import (
    IMG_SHAPE,
    NUM_CLASSES,
    UNFREEZE_AT,
    LR_P1,
    LR_P2,
)


def build_model(num_classes=NUM_CLASSES):

    base = tf.keras.applications.EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SHAPE,
    )

    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SHAPE)

    x = base(inputs, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(x)

    x = layers.Dropout(0.45)(x)

    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(x)

    x = layers.Dropout(0.35)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
    )(x)

    model = Model(
        inputs,
        outputs,
        name="DogSkinCNN_EfficientNetB3_6Class",
    )

    return model


def unfreeze_for_finetuning(model):

    base = model.get_layer("efficientnetb3")
    base.trainable = True

    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = (
                base.layers.index(layer) >= UNFREEZE_AT
            )

    trainable = sum(1 for layer in base.layers if layer.trainable)

    print(
        f"[model] Fine-tuning: "
        f"{trainable}/{len(base.layers)} base layers trainable"
    )

    return model


def compile_phase1(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LR_P1
        ),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.TopKCategoricalAccuracy(
                k=3,
                name="top3_acc",
            ),
        ],
    )

    return model


def compile_phase2(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LR_P2
        ),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.TopKCategoricalAccuracy(
                k=3,
                name="top3_acc",
            ),
        ],
    )

    return model
