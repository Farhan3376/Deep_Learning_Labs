import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import (
    ResNet101, MobileNetV2
)
from tensorflow.keras.applications.resnet import preprocess_input as preprocess_resnet
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_mobilenet
from tensorflow.keras.applications.resnet import decode_predictions as decode_resnet
from tensorflow.keras.applications.mobilenet_v2 import decode_predictions as decode_mobilenet
import numpy as np

# Step 2: Load and Preprocess the Image
def load_and_preprocess_image(img_path, model_name):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    if model_name == 'resnet101':
        return preprocess_resnet(img_array)
    elif model_name == 'mobilenet':
        return preprocess_mobilenet(img_array)

# Step 3: Load Pretrained Models
print("Loading pretrained models...")
resnet101_model = ResNet101(weights='imagenet')
mobilenet_model = MobileNetV2(weights='imagenet')

# Step 4: Make Predictions
def make_predictions(model, img_array, model_name):
    preds = model.predict(img_array)
    if model_name == 'resnet101':
        return decode_resnet(preds, top=5)
    elif model_name == 'mobilenet':
        return decode_mobilenet(preds, top=5)

def print_top_5_predictions(model, img_path, model_name):
    img_array = load_and_preprocess_image(img_path, model_name)
    predictions = make_predictions(model, img_array, model_name)
    print(f"Top 5 predictions for {model_name.upper()} model:")
    for i, pred in enumerate(predictions[0]):
        print(f"{i+1}. {pred[1]} ({pred[2]*100:.2f}% probability)")

# Step 5: Define Image Path
img_path = r"C:\Users\MOON COMPUTERS\OneDrive - National University of Sciences & Technology\masters\Deep Learning\football.jpg"

# Step 6: Get Predictions from Models
try:
    print_top_5_predictions(resnet101_model, img_path, 'resnet101')
    print("\n" + "="*50 + "\n")
    print_top_5_predictions(mobilenet_model, img_path, 'mobilenet')
except FileNotFoundError:
    print(f"Error: The file was not found at the path: {img_path}")
    print("Please update the 'img_path' variable with the correct location of your image.")
