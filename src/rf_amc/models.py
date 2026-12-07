"""CNN architectures for RF I/Q Automatic Modulation Classification.

Both architectures accept raw RadioML-shaped input tensors of shape (2, L) where
axis 0 indexes [I, Q] and axis 1 indexes discrete time samples t = 0..L-1.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_iq_conv1d(
    num_classes: int,
    frame_length: int = 128,
    dropout_rate: float = 0.4,
    dense_units: int = 256,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a phase-preserving 1D CNN for (2, L) I/Q frames.

    Uses Permute((2, 1)) rather than Reshape to transpose (2, L) -> (L, 2),
    guaranteeing that each temporal position t contains the simultaneous pair
    [I(t), Q(t)] as input channels to Conv1D filters.
    """
    inputs = layers.Input(shape=(2, frame_length), name="iq_input")
    x = layers.Permute((2, 1), name="iq_transpose_to_channels_last")(inputs)

    # Block 1: capture fine-grained symbol transitions and local phase trajectories
    x = layers.Conv1D(64, kernel_size=7, padding="same", use_bias=False, name="conv1d_1")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Activation("relu", name="relu_1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool_1")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="drop_1")(x)

    # Block 2: intermediate temporal-constellation features
    x = layers.Conv1D(128, kernel_size=5, padding="same", use_bias=False, name="conv1d_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Activation("relu", name="relu_2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool_2")(x)
    x = layers.Dropout(dropout_rate * 0.75, name="drop_2")(x)

    # Block 3: higher-order modulation signatures
    x = layers.Conv1D(256, kernel_size=3, padding="same", use_bias=False, name="conv1d_3")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Activation("relu", name="relu_3")(x)
    x = layers.GlobalAveragePooling1D(name="gap_1d")(x)

    x = layers.Dense(dense_units, activation="relu", name="fc_1")(x)
    x = layers.Dropout(dropout_rate, name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="modulation_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="iq_conv1d_amc")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_iq_conv2d(
    num_classes: int,
    frame_length: int = 128,
    dropout_rate: float = 0.4,
    dense_units: int = 256,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a 2D CNN preserving (I, Q) rows across time (VT-CNN2 inspired).

    Reshaping (2, L) -> (2, L, 1) only appends a singleton channel dimension,
    preserving row 0 = I(t) and row 1 = Q(t) before cross-channel (2, 5) fusion.
    """
    inputs = layers.Input(shape=(2, frame_length), name="iq_input")
    x = layers.Reshape((2, frame_length, 1), name="add_channel_dim")(inputs)

    # Per-channel temporal filtering on I and Q rows independently
    x = layers.Conv2D(64, kernel_size=(1, 7), padding="same", use_bias=False, name="conv2d_temporal")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Activation("relu", name="relu_1")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="drop_1")(x)

    # Cross-channel I/Q fusion: kernel height 2 spans both I and Q simultaneously
    x = layers.Conv2D(128, kernel_size=(2, 5), padding="valid", use_bias=False, name="conv2d_iq_fusion")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Activation("relu", name="relu_2")(x)
    x = layers.MaxPooling2D(pool_size=(1, 2), name="pool_2")(x)
    x = layers.Dropout(dropout_rate * 0.75, name="drop_2")(x)

    x = layers.Conv2D(256, kernel_size=(1, 3), padding="same", use_bias=False, name="conv2d_deep")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Activation("relu", name="relu_3")(x)
    x = layers.GlobalAveragePooling2D(name="gap_2d")(x)

    x = layers.Dense(dense_units, activation="relu", name="fc_1")(x)
    x = layers.Dropout(dropout_rate, name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="modulation_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="iq_conv2d_amc")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model(
    architecture: str,
    num_classes: int,
    frame_length: int = 128,
    dropout_rate: float = 0.4,
    dense_units: int = 256,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Factory function returning the requested compiled AMC model."""
    builders = {
        "iq_conv1d": build_iq_conv1d,
        "iq_conv2d": build_iq_conv2d,
    }
    if architecture not in builders:
        raise ValueError(f"Unknown architecture '{architecture}'. Available: {sorted(builders)}")
    return builders[architecture](
        num_classes=num_classes,
        frame_length=frame_length,
        dropout_rate=dropout_rate,
        dense_units=dense_units,
        learning_rate=learning_rate,
    )
