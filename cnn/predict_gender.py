import os
import cv2
import numpy as np
import tensorflow as tf

# -------------------------------------------------
# Configuration
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_gender_tl.h5")

IMG_HEIGHT = 128
IMG_WIDTH = 128

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[predict_gender] Successfully loaded gender TL model.")
    except Exception as e:
        print(f"[predict_gender] Failed to load gender TL model: {e}")

# -------------------------------------------------
# Prediction
# -------------------------------------------------
def predict_gender(img_path):
    """
    Predicts Male or Female from the given fingerprint image path.
    Returns:
        tuple (predicted_label: str, confidence: float)
        e.g., ("Male", 0.95)
    """
    if model is None:
        return ("Unknown", 0.0)

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"[predict_gender] Could not read image: {img_path}")

    # Convert to RGB (3 channels) if it's grayscale loaded as BGR
    # cv2.imread loads as BGR by default, we just ensure it's RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to match model requirements
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    
    # Needs batch dimensions -> (1, 128, 128, 3)
    img = np.expand_dims(img, axis=0)

    # Predict using the TL model
    prob = model.predict(img, verbose=0)[0][0]

    # Binary classification: M = 1, F = 0
    if prob >= 0.5:
        return ("Male", float(prob))
    else:
        return ("Female", float(1.0 - prob))
