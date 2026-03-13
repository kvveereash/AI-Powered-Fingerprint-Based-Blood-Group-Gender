import os
import cv2
import numpy as np
import tensorflow as tf

# -------------------------------------------------
# Configuration & Safe Model Loading
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATHS = [
    os.path.join(BASE_DIR, "model_resnet50_best.h5"),
    os.path.join(BASE_DIR, "model_resnet50.h5"),
    os.path.join(BASE_DIR, "model_custom_cnn.h5")
]

model = None
USING_RESNET = False

for path in MODEL_PATHS:
    if os.path.exists(path):
        try:
            model = tf.keras.models.load_model(path)
            if "resnet50" in path.lower():
                USING_RESNET = True
            print(f"[predict_cnn] Loaded model from: {os.path.basename(path)}")
            break
        except Exception as e:
            print(f"[predict_cnn] Failed to load {path}: {e}")

if model is None:
    print("[predict_cnn] WARNING: No CNN model could be loaded.")

# -------------------------------------------------
# Preprocessing
# -------------------------------------------------
def preprocess_cnn(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Could not read image: {path}")

    if USING_RESNET:
        # Resizing to ResNet50 requirement (224x224)
        img = cv2.resize(img, (224, 224))
        img = img.astype("float32") / 255.0
        # ResNet50 requires 3 channels (RGB)
        img_rgb = np.stack((img,)*3, axis=-1)
        # Needs batch dimension: shape becomes (1, 224, 224, 3)
        img_rgb = np.expand_dims(img_rgb, axis=0)
        return img_rgb
    else:
        # Custom CNN requirement (128x128, 1 channel)
        img = cv2.resize(img, (128, 128))
        img = img.astype("float32") / 255.0
        # Shape becomes (1, 128, 128, 1)
        img = np.expand_dims(img, axis=-1)
        img = np.expand_dims(img, axis=0)
        return img

# -------------------------------------------------
# Prediction
# -------------------------------------------------
def predict_cnn(img_path):
    if model is None:
        return np.ones(8) / 8.0  # Fallback uniform probs
        
    img = preprocess_cnn(img_path)
    probs = model.predict(img, verbose=0)[0]
    return probs
