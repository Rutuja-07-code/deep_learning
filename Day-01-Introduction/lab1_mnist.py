"""Day 1, Lab 1: Train a dense neural network on MNIST.

Run:
    pip install -r requirements.txt
    python Day-01-Introduction/lab1_mnist.py
"""

import tensorflow as tf

# Load the MNIST handwritten-digits dataset.
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values from [0, 255] to [0, 1].
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build a simple feed-forward neural network.
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])

# Configure the model for training.
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Train for five epochs and evaluate on the test dataset each epoch.
model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_data=(x_test, y_test),
)
import numpy as np

predictions = model.predict(x_test[:5])

for i in range(5):
    predicted_digit = np.argmax(predictions[i])

    print("Predicted:", predicted_digit)
    print("Actual:", y_test[i])