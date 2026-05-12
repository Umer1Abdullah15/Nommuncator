# inference.py
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ------------------- Load Model -------------------
def load_trained_model(model_path):
    model = tf.keras.models.load_model("path/to/model.keras")
    print(f"✅ Model loaded from {model_path}")
    model.summary()
    return model

# ------------------- Predict Function -------------------
def predict_digit(model, img_path, img_size=64):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(img_size, img_size))
    img_array = image.img_to_array(img) / 255.0   # normalize to [0,1]
    img_array = np.expand_dims(img_array, axis=0) # shape (1, 64, 64, 3)

    # Run prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]

    print(f"👉 Predicted digit: {predicted_class}")
    return predicted_class

# ------------------- Main -------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained .keras model")
    parser.add_argument("--image", required=True, help="Path to test image (JPG/PNG)")
    args = parser.parse_args()

    # Load model
    model = load_trained_model(args.model)

    # Predict digit
    predict_digit(model, args.image)
