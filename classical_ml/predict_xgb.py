import os
import sys
import joblib
import numpy as np

sys.path.append(os.path.abspath(".."))
from labels import CLASS_LABELS
from classical_ml.preprocessing import preprocess_image
from classical_ml.feature_extraction import extract_sift

MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
BOW_PATH = os.path.join(os.path.dirname(__file__), "bow.pkl")

xgb_model = joblib.load(MODEL_PATH)
bow = joblib.load(BOW_PATH)

def predict_xgb(img_path):
    img = preprocess_image(img_path)
    descriptors = extract_sift(img)

    if descriptors is None:
        return np.zeros(len(CLASS_LABELS))

    features = bow.transform(descriptors).reshape(1, -1)
    probs = xgb_model.predict_proba(features)[0]
    return probs
