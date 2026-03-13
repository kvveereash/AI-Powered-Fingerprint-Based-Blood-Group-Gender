import os
import sys
import numpy as np
import joblib
from xgboost import XGBClassifier

# -------------------------------------------------
# Add project root to path
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from labels import CLASS_LABELS
from classical_ml.preprocessing import preprocess_image
from classical_ml.feature_extraction import extract_sift
from classical_ml.bow_encoder import BoWEncoder
from classical_ml.dataset_loader import load_dataset

# -------------------------------------------------
# Dataset path
# -------------------------------------------------
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset", "dataset_blood_group")

# -------------------------------------------------
# Load dataset
# -------------------------------------------------
paths, labels = load_dataset(DATASET_DIR)
print(f"Loaded {len(paths)} images")

# -------------------------------------------------
# Extract SIFT descriptors
# -------------------------------------------------
all_descriptors = []
image_descriptors = []

for i, path in enumerate(paths):
    img = preprocess_image(path)
    desc = extract_sift(img)

    if desc is not None:
        all_descriptors.append(desc)
        image_descriptors.append(desc)

    if i % 50 == 0:
        print(f"Processed {i}/{len(paths)} images")

all_descriptors = np.vstack(all_descriptors)

# -------------------------------------------------
# Bag of Visual Words
# -------------------------------------------------
print("Fitting Bag of Visual Words encoder...")
bow = BoWEncoder(n_clusters=80)  # reduced for speed
bow.fit(all_descriptors)

X = np.array([bow.transform(d) for d in image_descriptors])

# -------------------------------------------------
# Encode labels (CRITICAL FIX)
# -------------------------------------------------
y = np.array([CLASS_LABELS.index(label) for label in labels], dtype=np.int32)

# -------------------------------------------------
# Compute sample weights to handle class imbalance
# -------------------------------------------------
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
class_weight_dict = dict(enumerate(class_weights))
sample_weights = np.array([class_weight_dict[label] for label in y])
print("Class weights (balanced):")
for idx, label in enumerate(CLASS_LABELS):
    print(f"  {label}: {class_weight_dict.get(idx, 'N/A'):.3f}")

# -------------------------------------------------
# Train XGBoost (FIXED CONFIG)
# -------------------------------------------------
print("Training XGBoost classifier...")
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=len(CLASS_LABELS),
    eval_metric="mlogloss",
    use_label_encoder=False,
    verbosity=1
)

model.fit(X, y, sample_weight=sample_weights, eval_set=[(X, y)])

# -------------------------------------------------
# Save model and BoW
# -------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
BOW_PATH = os.path.join(os.path.dirname(__file__), "bow.pkl")

joblib.dump(model, MODEL_PATH)
joblib.dump(bow, BOW_PATH)

print("✅ XGBoost training complete")
print(f"Model saved at: {MODEL_PATH}")
print(f"BoW encoder saved at: {BOW_PATH}")
