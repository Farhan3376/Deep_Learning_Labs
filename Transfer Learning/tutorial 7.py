# ============================================================
# Tutorial 7: Transfer Learning
# Compare Feature Extraction vs Fine-Tuning
# Models: VGG16, ResNet50, Custom CNN
# ============================================================

# Step 1: Import Libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

print("TensorFlow version:", tf.__version__)

# -------------------------------------------------------------
# Step 2: Load and Preprocess CIFAR-10 Dataset
# -------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Normalize pixel values
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

input_shape = (32, 32, 3)

# Optional: Data Augmentation for better generalization
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
datagen.fit(x_train)

# Early stopping callback
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

# =============================================================
# Model 1: VGG16 Feature Extraction
# =============================================================
print("\n🧩 Training VGG16 (Feature Extraction)...")

base_vgg = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
for layer in base_vgg.layers:
    layer.trainable = False

x = base_vgg.output
x = layers.Flatten()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(10, activation='softmax')(x)
vgg_feat = Model(inputs=base_vgg.input, outputs=output)

vgg_feat.compile(optimizer=Adam(learning_rate=0.001),
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])

history_vgg_feat = vgg_feat.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_test, y_test),
    callbacks=[early_stop]
)

# =============================================================
# Model 2: ResNet50 Fine-Tuning
# =============================================================
print("\n🧠 Training ResNet50 (Fine-Tuning)...")

base_resnet = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
for layer in base_resnet.layers:
    layer.trainable = False

x = base_resnet.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(10, activation='softmax')(x)
resnet_finetune = Model(inputs=base_resnet.input, outputs=output)

# Initial training (frozen layers)
resnet_finetune.compile(optimizer=Adam(learning_rate=0.001),
                        loss='categorical_crossentropy',
                        metrics=['accuracy'])
resnet_finetune.fit(datagen.flow(x_train, y_train, batch_size=64),
                    epochs=5,
                    validation_data=(x_test, y_test))

# Unfreeze last blocks for fine-tuning
for layer in base_resnet.layers:
    if layer.name.startswith(('conv4_block', 'conv5_block')):
        layer.trainable = True

# Recompile with smaller learning rate
resnet_finetune.compile(optimizer=Adam(learning_rate=1e-5),
                        loss='categorical_crossentropy',
                        metrics=['accuracy'])

history_resnet_fine = resnet_finetune.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_test, y_test),
    callbacks=[early_stop]
)

# =============================================================
# Model 3: ResNet50 Feature Extraction
# =============================================================
print("\n⚙️ Training ResNet50 (Feature Extraction)...")

base_resnet_feat = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
for layer in base_resnet_feat.layers:
    layer.trainable = False

x = base_resnet_feat.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(10, activation='softmax')(x)
resnet_feat = Model(inputs=base_resnet_feat.input, outputs=output)

resnet_feat.compile(optimizer=Adam(learning_rate=0.001),
                    loss='categorical_crossentropy',
                    metrics=['accuracy'])

history_resnet_feat = resnet_feat.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_test, y_test),
    callbacks=[early_stop]
)

# =============================================================
# Model 4: VGG16 Fine-Tuning
# =============================================================
print("\n🧩 Training VGG16 (Fine-Tuning)...")

base_vgg_fine = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
for layer in base_vgg_fine.layers:
    layer.trainable = False

x = base_vgg_fine.output
x = layers.Flatten()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(10, activation='softmax')(x)
vgg_finetune = Model(inputs=base_vgg_fine.input, outputs=output)

vgg_finetune.compile(optimizer=Adam(learning_rate=0.001),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
vgg_finetune.fit(datagen.flow(x_train, y_train, batch_size=64),
                 epochs=5,
                 validation_data=(x_test, y_test))

# Unfreeze deeper layers (block4, block5)
for layer in base_vgg_fine.layers:
    if layer.name.startswith(('block4', 'block5')):
        layer.trainable = True

vgg_finetune.compile(optimizer=Adam(learning_rate=1e-5),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])

history_vgg_fine = vgg_finetune.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_test, y_test),
    callbacks=[early_stop]
)

# =============================================================
# Model 5: Custom CNN (Baseline)
# =============================================================
print("\n🧰 Training Custom CNN...")

custom_model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

custom_model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])

history_custom = custom_model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_test, y_test),
    callbacks=[early_stop]
)

# =============================================================
# Step 6: Evaluation
# =============================================================
print("\n📊 Evaluating all models...\n")
results = {
    "VGG16 (Feature Extraction)": vgg_feat.evaluate(x_test, y_test, verbose=0)[1],
    "ResNet50 (Fine-Tuning)": resnet_finetune.evaluate(x_test, y_test, verbose=0)[1],
    "ResNet50 (Feature Extraction)": resnet_feat.evaluate(x_test, y_test, verbose=0)[1],
    "VGG16 (Fine-Tuning)": vgg_finetune.evaluate(x_test, y_test, verbose=0)[1],
    "Custom CNN": custom_model.evaluate(x_test, y_test, verbose=0)[1]
}

for model_name, acc in results.items():
    print(f"{model_name}: {acc*100:.2f}% Accuracy")

# =============================================================
# Step 7: Plot Comparison
# =============================================================
plt.figure(figsize=(10,6))
plt.barh(list(results.keys()), [v*100 for v in results.values()], color='skyblue')
plt.xlabel('Accuracy (%)')
plt.title('Transfer Learning Comparison (CIFAR-10)')
plt.xlim(60, 100)
plt.show()
