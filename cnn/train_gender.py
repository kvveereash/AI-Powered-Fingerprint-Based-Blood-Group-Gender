import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt

# -------------------------------------------------
# Configuration
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "dataset_gender")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "model_gender_tl.h5")
PLOT_SAVE_PATH = os.path.join(BASE_DIR, "cnn", "training_history_gender_tl.png")

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 30

def train_gender_model():
    print("--------------------------------------------------")
    print("Starting Gender Prediction Training (Transfer Learning)")
    print("--------------------------------------------------")
    
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        print("Please ensure you have structured your data as:")
        print("  dataset/dataset_gender/")
        print("      ├── Male/")
        print("      └── Female/")
        return

    # 1. Data Augmentation & Loading
    # We use ImageDataGenerator and split 20% of data for validation.
    # We enable robust augmentation to handle rotations and shifts.
    datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    print("\nPreparing Training Data...")
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',   # Male/Female
        color_mode='rgb',      # Transfer learning requires 3 channels
        subset='training',
        shuffle=True
    )

    print("Preparing Validation Data...")
    val_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        color_mode='rgb',
        subset='validation',
        shuffle=False
    )

    print(f"\nClass Indices map: {train_generator.class_indices}")

    # 2. Build Model (Transfer Learning with MobileNetV2)
    print("\nBuilding Model...")
    # Load MobileNetV2 without the top classification layer, with pre-trained ImageNet weights.
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    
    # Freeze the base model automatically imported weights to prevent them from updating initially
    base_model.trainable = False

    # Add custom classification head on top
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x) # Binary output (0 or 1)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile the model
    # We use Adam with an initial learning rate of 1e-3
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # 3. Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=1e-6,
        verbose=1
    )
    model_checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )

    # 4. Train Model
    print("\nStarting Training Strategy...")
    # Add class weights implicitly if there's an imbalance? (Optional, handled by robust aug mostly)
    
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[early_stop, reduce_lr, model_checkpoint],
        verbose=1
    )

    # 5. Plot History
    print("\nPlotting Training History...")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')

    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH)
    print(f"Training history plot saved to {PLOT_SAVE_PATH}")
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_gender_model()
