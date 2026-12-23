import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2S
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization,
    Reshape,
    Multiply
)
from tensorflow.keras.models import Model


def build_model(
    num_classes,
    input_shape=(260, 260, 3),
    dropout_1=0.40,
    dropout_2=0.25,
    dense_1=256,
    dense_2=128
):
    # CHANGED: EfficientNetB0 -> EfficientNetV2S (stronger SOTA backbone)
    base_model = EfficientNetV2S(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    base_model.trainable = False

    x = base_model.output

    # NEW: Channel Attention block (learns which feature channels matter most)
    channels = x.shape[-1]
    attn = GlobalAveragePooling2D(name="ca_pool")(x)
    attn = Dense(channels // 8, activation="relu", name="ca_fc1")(attn)
    attn = Dense(channels, activation="sigmoid", name="ca_fc2")(attn)
    attn = Reshape((1, 1, channels), name="ca_reshape")(attn)
    x = Multiply(name="ca_scale")([x, attn])

    # Classification Head
    x = GlobalAveragePooling2D(name="head_global_pool")(x)
    x = BatchNormalization(name="head_batch_norm")(x)
    x = Dense(dense_1, activation="relu", name="head_dense_1")(x)
    x = Dropout(dropout_1, name="head_dropout_1")(x)
    x = Dense(dense_2, activation="relu", name="head_dense_2")(x)
    x = Dropout(dropout_2, name="head_dropout_2")(x)
    output = Dense(num_classes, activation="softmax", dtype="float32", name="head_output")(x)

    model = Model(
        inputs=base_model.input,
        outputs=output,
        name="skin_efficientnet_v2s_ca"
    )
    return model, base_model


# CHANGED: freeze_ratio=0.40 -> Top 60% layers fine-tune hongi (pehle 30% thi)
def configure_fine_tuning(model, base_model, freeze_ratio=0.40):
    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_count = int(total_layers * freeze_ratio)

    for layer in base_model.layers[:freeze_count]:
        layer.trainable = False

    for layer in base_model.layers[freeze_count:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"Fine-tuning: {trainable}/{total_layers} base layers trainable")
    return model
