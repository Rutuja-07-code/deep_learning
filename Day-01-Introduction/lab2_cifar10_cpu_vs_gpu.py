"""Day 1, Lab 2: Measure CNN training time on CPU and GPU.

Run this script once with a CPU runtime and once with a GPU runtime.
The script reports elapsed time for one training epoch.
"""

import time

import tensorflow as tf

# Load CIFAR-10 training images and labels.
(x_train, y_train), _ = tf.keras.datasets.cifar10.load_data()

# Normalize image pixel values from [0, 255] to [0, 1].
x_train = x_train / 255.0

layers = tf.keras.layers

# Build a convolutional neural network.
model = tf.keras.Sequential([
    tf.keras.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

start_time = time.time()

model.fit(
    x_train,
    y_train,
    epochs=1,
    batch_size=64,
)

elapsed_seconds = round(time.time() - start_time)
print("Seconds for one epoch:", elapsed_seconds)
print("Visible TensorFlow devices:", tf.config.list_physical_devices())

import numpy as np

# Load test images and labels
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize test images
x_test = x_test / 255.0

# Predict first 5 images
predictions = model.predict(x_test[:5])

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

for i in range(5):
    predicted_class = np.argmax(predictions[i])
    actual_class = int(y_test[i][0])

    print("Predicted:", class_names[predicted_class])
    print("Actual:", class_names[actual_class])