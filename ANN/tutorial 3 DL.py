# import numpy as np
# import matplotlib.pyplot as plt
# from tensorflow.keras.datasets import mnist
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Flatten
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.optimizers import Adam

# (x_train, y_train), (x_test, y_test) = mnist.load_data()

# x_train = x_train.astype('float32')/ 255.0
# x_test = x_test.astype('float32')/ 255.0

# y_train = to_categorical(y_train, 10)
# y_test = to_categorical(y_test, 10)

# model = Sequential([
#     Flatten(input_shape = (28, 28)),
#     Dense(128, activation= 'relu'),
#     Dense(64, activation= 'relu'),
#     Dense(10, activation= 'relu')
# ])

# model.summary()
# model.compile(optimizer = Adam(), loss= 'categorical_crossentropy', metrics=['accuracy'])

# history = model.fit(x_train, y_train, epochs=10, bach_size= 32, validation_split= 0.2)

# test_loss, test_accuracy = model.evaluate(x_test, y_test)

# print(f"testaccuracy: {test_accuracy:4f}")
# plt.figure(figsize=(12, 5))  # Create a figure with a specific size

# # Plot training & validation accuracy values
# plt.subplot(1, 2, 1)  # Create a subplot for accuracy
# plt.plot(history.history['accuracy'], label='Train Accuracy')  # Plot training accuracy
# plt.plot(history.history['val_accuracy'], label='Val Accuracy')  # Plot validation accuracy
# plt.title('Model Accuracy')  # Set the title
# plt.xlabel('Epochs')  # Set x-axis label
# plt.ylabel('Accuracy')  # Set y-axis label
# plt.legend()  # Show legend
# plt.grid()  # Add grid lines

# # Plot training & validation loss values
# plt.subplot(1, 2, 2)  # Create a subplot for loss
# plt.plot(history.history['loss'], label='Train Loss')  # Plot training loss
# plt.plot(history.history['val_loss'], label='Val Loss')  # Plot validation loss
# plt.title('Model Loss')  # Set the title
# plt.xlabel('Epochs')  # Set x-axis label
# plt.ylabel('Loss')  # Set y-axis label
# plt.legend()  # Show legend
# plt.grid()  # Add grid lines

# plt.tight_layout()  # Adjust subplots to fit into figure area.


import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

optimizers = {
    "SGD": SGD(learning_rate=0.01),
    "RMSprop": RMSprop(learning_rate=0.001),
    "Adam": Adam(learning_rate=0.001)
}

(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.astype('float32')/ 255.0
x_test = x_test.astype('float32')/ 255.0

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

model = Sequential([
    Flatten(input_shape = (28, 28)),
    Dense(256, activation='relu'),
    Dense(128, activation= 'tanh'),
    Dense(64, activation= 'sigmoid'),
    Dense(10, activation= 'softmax')
])

model.summary()
model.compile(optimizer = Adam(), loss= 'categorical_crossentropy', metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=10, batch_size= 32, validation_split= 0.2)

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print(f"testaccuracy: {test_accuracy:4f}")
plt.figure(figsize=(12, 5))  # Create a figure with a specific size

# Plot training & validation accuracy values
plt.subplot(1, 2, 1)  # Create a subplot for accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')  # Plot training accuracy
plt.plot(history.history['val_accuracy'], label='Val Accuracy')  # Plot validation accuracy
plt.title('Model Accuracy')  # Set the title
plt.xlabel('Epochs')  # Set x-axis label
plt.ylabel('Accuracy')  # Set y-axis label
plt.legend()  # Show legend
plt.grid()  # Add grid lines

# Plot training & validation loss values
plt.subplot(1, 2, 2)  # Create a subplot for loss
plt.plot(history.history['loss'], label='Train Loss')  # Plot training loss
plt.plot(history.history['val_loss'], label='Val Loss')  # Plot validation loss
plt.title('Model Loss')  # Set the title
plt.xlabel('Epochs')  # Set x-axis label
plt.ylabel('Loss')  # Set y-axis label
plt.legend()  # Show legend
plt.grid()  # Add grid lines

plt.tight_layout()  # Adjust subplots to fit into figure area.


predictions = model.predict(x_test)

# Display the first test image and its predicted label
plt.figure(figsize=(5, 5))  # Create a figure for the image
plt.imshow(x_test[0], cmap='gray')  # Show the first test image in grayscale
plt.title(f"True Label: {np.argmax(y_test[0])}, Predicted: {np.argmax(predictions[0])}")  # Display true and predicted label
plt.axis('off')  # Hide the axis
plt.show()  # Display the image

# Display a grid of images with true and predicted labels
num_images = 9  # Number of images to display
plt.figure(figsize=(10, 10))  # Create a figure for the grid of images
for i in range(num_images):
    plt.subplot(3, 3, i + 1)  # Create a 3x3 grid of subplots
    plt.imshow(x_test[i], cmap='gray')  # Show each test image in grayscale
    plt.title(f"True: {np.argmax(y_test[i])}, Predicted: {np.argmax(predictions[i])}")  # Display true and predicted label
    plt.axis('off')  # Hide the axis
plt.tight_layout()  # Adjust subplots to fit into figure area.
plt.show()  # Display the grid of images