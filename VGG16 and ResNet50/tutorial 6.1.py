# -----------------------------------------------------------
# Transfer Learning: Sports Image Classification (100 classes)
# Using ResNet101 and MobileNetV2
# -----------------------------------------------------------

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet101, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

# ==========================
# 1. SETUP PATHS
# ==========================
# ⚠️ Change this path to your dataset location
base_dir = r"C:\Users\MOON COMPUTERS\OneDrive - National University of Sciences & Technology\masters\Deep Learning\sports"

train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "valid")
test_dir = os.path.join(base_dir, "test")

# ==========================
# 2. DATA PREPROCESSING
# ==========================
img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=img_size, batch_size=batch_size, class_mode='categorical'
)
val_gen = val_datagen.flow_from_directory(
    val_dir, target_size=img_size, batch_size=batch_size, class_mode='categorical'
)
test_gen = test_datagen.flow_from_directory(
    test_dir, target_size=img_size, batch_size=batch_size, class_mode='categorical', shuffle=False
)

num_classes = train_gen.num_classes
print(f"Detected {num_classes} classes")

# ==========================
# 3. DEFINE A FUNCTION TO BUILD MODEL
# ==========================
def build_transfer_model(base_model, num_classes):
    base_model.trainable = False  # freeze convolutional base
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    return model

# ==========================
# 4. RESNET101 MODEL
# ==========================
print("\nTraining ResNet101 model...")
resnet_base = ResNet101(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
resnet_model = build_transfer_model(resnet_base, num_classes)

resnet_model.compile(optimizer=Adam(learning_rate=1e-4),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])

history_resnet = resnet_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# Evaluate
resnet_loss, resnet_acc = resnet_model.evaluate(test_gen)
print(f"\n✅ ResNet101 Test Accuracy: {resnet_acc*100:.2f}%")

# ==========================
# 5. MOBILENETV2 MODEL
# ==========================
print("\nTraining MobileNetV2 model...")
mobilenet_base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
mobilenet_model = build_transfer_model(mobilenet_base, num_classes)

mobilenet_model.compile(optimizer=Adam(learning_rate=1e-4),
                        loss='categorical_crossentropy',
                        metrics=['accuracy'])

history_mobile = mobilenet_model.fit(
    train_gen,
    epochs=10
)

# Evaluate
mobile_loss, mobile_acc = mobilenet_model.evaluate(test_gen)
print(f"\n✅ MobileNetV2 Test Accuracy: {mobile_acc*100:.2f}%")

# ==========================
# 6. VISUALIZE TRAINING RESULTS
# ==========================
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history_resnet.history['accuracy'], label='ResNet101 Train')
plt.plot(history_resnet.history['val_accuracy'], label='ResNet101 Val')
plt.title('ResNet101 Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_mobile.history['accuracy'], label='MobileNetV2 Train')
plt.plot(history_mobile.history['val_accuracy'], label='MobileNetV2 Val')
plt.title('MobileNetV2 Accuracy')
plt.legend()

plt.show()
