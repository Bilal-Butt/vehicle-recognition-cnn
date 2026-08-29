"""CNN architecture for the vehicle recognition project.

Kept close to the original architecture (4 conv blocks + 2 dense hidden
layers) but factored into a function so the number of output classes and
input size are configurable instead of hardcoded.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(num_classes: int, input_shape=(96, 96, 3)) -> tf.keras.Model:
    """Builds and returns the (uncompiled) CNN classifier."""
    model = models.Sequential([
        layers.Conv2D(16, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model
