import os
import pickle

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

DATASET_PATH = r"C:\DLASSIGNMENT2\dataset\cifar-10-batches-py"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images.astype("float32") / 255.0, np.array(batch[b"labels"])


x_train_list, y_train_list = [], []
for i in range(1, 6):
    images, labels = load_batch(os.path.join(DATASET_PATH, f"data_batch_{i}"))
    x_train_list.append(images)
    y_train_list.append(labels)

x_train = np.concatenate(x_train_list, axis=0)
y_train = np.concatenate(y_train_list, axis=0)
x_test, y_test = load_batch(os.path.join(DATASET_PATH, "test_batch"))

print("Dataset Loaded Successfully!")
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", x_test.shape)
print("Testing labels:", y_test.shape)


def build_model():
    return models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])


model = build_model()
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("\nStarting Training...")
history = model.fit(x_train, y_train, epochs=15, batch_size=64, validation_split=0.1, verbose=0)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")



model.save("real_time_object_cnn.keras")
print("\nModel saved successfully: real_time_object_cnn.keras")
