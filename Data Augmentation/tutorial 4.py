import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import img_to_array, load_img
import os
import numpy as np

# Folder to save augmented images
save_folder = r"C:\Users\MOON COMPUTERS\OneDrive - National University of Sciences & Technology\masters\Deep Learning\Augmented Images"
os.makedirs(save_folder, exist_ok=True)

# Data augmentation settings
datagen = ImageDataGenerator(
    rotation_range=40,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=(0.5, 1.5)
)

# Load and preprocess image
img = load_img(r"image.jpg")  # replace with your image path
x = img_to_array(img)
x = x.reshape((1,) + x.shape)

# Generate and store augmented images
augmented_images = []
for i, batch in enumerate(datagen.flow(
    x,
    batch_size=1,
    save_to_dir=save_folder,
    save_prefix='image',
    save_format='jpeg'
)):
    augmented_images.append(batch[0].astype('uint8'))
    if len(augmented_images) >= 40:
        break

print(f"✅ {len(augmented_images)} augmented images saved in:\n{os.path.abspath(save_folder)}")

# --- Display all augmented images in a 10x4 grid ---
rows, cols = 10, 4
fig, axes = plt.subplots(rows, cols, figsize=(30, 40))  # Adjust figure size as needed

for i, ax in enumerate(axes.flat):
    ax.imshow(augmented_images[i].astype('uint8'))
    ax.axis('off')

plt.tight_layout()
plt.show()
