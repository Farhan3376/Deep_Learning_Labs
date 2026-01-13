# --- All previous code for loading and preprocessing data remains the same ---
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# Load and preprocess data (as before)
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
train_images, test_images = train_images / 255.0, test_images / 255.0
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Define the MODIFIED model architecture
modified_model = models.Sequential([
    # Block 1
    layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    # Block 2
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    # Flattening and Dense Layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax') # Output layer remains the same
])

# Compile the modified model
modified_model.compile(optimizer='adam',
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

# Display the new architecture summary
print("--- Modified Model Summary ---")
modified_model.summary()

# Train the modified model
print("\n--- Training Modified Model ---")
modified_history = modified_model.fit(train_images, train_labels, epochs=15, # Increased epochs for deeper model
                                      validation_data=(test_images, test_labels))

# Evaluate the modified model
test_loss, test_acc = modified_model.evaluate(test_images,  test_labels, verbose=2)
print(f"\nModified Model Test Accuracy: {test_acc}")

