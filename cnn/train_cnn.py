import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# -------------------------------------------------
# Fix imports when running from cnn/ folder
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
from labels import CLASS_LABELS

# -------------------------------------------------
# TensorFlow-safe Keras bindings (CRITICAL FIX)
# -------------------------------------------------
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
layers = tf.keras.layers
models = tf.keras.models

# -------------------------------------------------
# Configuration
# -------------------------------------------------
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset", "dataset_blood_group")

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = len(CLASS_LABELS)
LEARNING_RATE = 0.001

# -------------------------------------------------
# Main training function
# -------------------------------------------------
def main():

    print("Checking dataset path:")
    print(os.path.abspath(DATASET_DIR))

    if not os.path.exists(DATASET_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    # -------------------------------------------------
    # Data Generators (Fingerprint-safe augmentation)
    # -------------------------------------------------
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=False,   # flipping fingerprints is unsafe
        fill_mode="nearest"
    )

    print("\nLoading Training Data...")
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        class_mode="categorical",
        classes=CLASS_LABELS,          # 🔴 CRITICAL
        subset="training"
    )

    print("\nLoading Validation Data...")
    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        class_mode="categorical",
        classes=CLASS_LABELS,          # 🔴 CRITICAL
        subset="validation"
    )

    # -------------------------------------------------
    # Verify class mapping (DO NOT SKIP)
    # -------------------------------------------------
    print("\nCNN class indices (must match labels.py):")
    print(train_generator.class_indices)

    # -------------------------------------------------
    # Custom CNN Architecture
    # -------------------------------------------------
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu",
                      input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax")  # 🔴 REQUIRED
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # -------------------------------------------------
    # Compute class weights to handle imbalance
    # -------------------------------------------------
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weight_dict = dict(enumerate(class_weights))
    print("\nClass weights (balanced):")
    for idx, label in enumerate(CLASS_LABELS):
        print(f"  {label}: {class_weight_dict[idx]:.3f}")

    # -------------------------------------------------
    # Callbacks
    # -------------------------------------------------
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(os.path.dirname(__file__), "model_custom_cnn_best.h5"),
            monitor="val_loss", save_best_only=True,
            verbose=1
        ),
    ]

    # -------------------------------------------------
    # Training
    # -------------------------------------------------
    print(f"\nStarting CNN training for {EPOCHS} epochs...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
    )

    # -------------------------------------------------
    # Save model safely inside cnn/
    # -------------------------------------------------
    model_path = os.path.join(os.path.dirname(__file__), "model_custom_cnn.h5")
    model.save(model_path)
    print(f"\nCNN model saved at: {model_path}")

    # -------------------------------------------------
    # Plot training history
    # -------------------------------------------------
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    epochs_range = range(len(acc))

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.legend()
    plt.title("Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.legend()
    plt.title("Loss")

    plot_path = os.path.join(os.path.dirname(__file__),
                             "training_history_cnn.png")
    plt.savefig(plot_path)
    print(f"Training history plot saved at: {plot_path}")

# -------------------------------------------------
# Entry point
# -------------------------------------------------
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("❌ Error during CNN training:")
        print(e)
