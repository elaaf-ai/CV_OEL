
# Project Name: Facial Emotion Recognition App
# Lab: Open Ended Lab (Lab 8) - Project 2
# Roll Number: [23-AI-70]

import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import classification_report


DATASET_PATH = "fer2013"  # Folder should have: train/ and test/ subfolders
IMG_SIZE = 48             # FER images are 48x48
BATCH_SIZE = 64
EPOCHS_FLAT = 5
EPOCHS_CNN = 10
EPOCHS_TRANSFER = 5

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
NUM_CLASSES = len(EMOTIONS)


# Training generator: with augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,          # Normalize pixel values to [0, 1]
    horizontal_flip=True,       # Random horizontal flip
    rotation_range=10,          # Random rotation up to 10 degrees
    zoom_range=0.1              # Random zoom
)

# Testing generator: only normalization (no augmentation)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",     # FER images are grayscale
    class_mode="categorical",
    batch_size=BATCH_SIZE
)

test_generator = test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Classes:", train_generator.class_indices)



def show_sobel_edges(generator, num_images=5):
    """Apply Sobel edge detection on sample images."""
    images, labels = next(generator)
    fig, axes = plt.subplots(num_images, 2, figsize=(8, num_images * 3))
    fig.suptitle("Original vs Sobel Edge Detection", fontsize=14)

    for i in range(num_images):
        img = (images[i, :, :, 0] * 255).astype(np.uint8)

        # Sobel in X and Y direction
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel_combined = np.uint8(np.clip(sobel_combined, 0, 255))

        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_title(f"Original - {EMOTIONS[np.argmax(labels[i])]}")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(sobel_combined, cmap='gray')
        axes[i, 1].set_title("Sobel Edges")
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()

show_sobel_edges(train_generator)



INPUT_SIZE = IMG_SIZE * IMG_SIZE  # 48x48 = 2304

flat_model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    layers.Flatten(),                        # Flatten 48x48 to 2304

    layers.Dense(256, activation='relu'),    # Hidden Layer 1
    layers.Dense(128, activation='relu'),    # Hidden Layer 2 (extra layer for comparison)

    layers.Dense(NUM_CLASSES, activation='softmax')  # Output: 7 emotion classes
], name="Flat_NN")

flat_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
flat_model.summary()

print("\n--- Training Flat NN ---")
flat_history = flat_model.fit(
    train_generator,
    epochs=EPOCHS_FLAT,
    validation_data=test_generator
)

flat_loss, flat_acc = flat_model.evaluate(test_generator)
print(f"\nFlat NN Test Accuracy: {flat_acc:.4f}")



cnn_model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    # Block 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    # Dense Head
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),         # Dropout to reduce overfitting
    layers.Dense(NUM_CLASSES, activation='softmax')

], name="CNN_Scratch")

cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn_model.summary()

# Verify trainable parameters per layer (as required)
print("\nTrainable params per layer:")
for layer in cnn_model.layers:
    print(f"  {layer.name}: {layer.count_params()} params")

print("\n--- Training CNN ---")
cnn_history = cnn_model.fit(
    train_generator,
    epochs=EPOCHS_CNN,
    validation_data=test_generator
)

cnn_loss, cnn_acc = cnn_model.evaluate(test_generator)
print(f"\nCNN Test Accuracy: {cnn_acc:.4f}")



print("\n========== MODEL COMPARISON ==========")
print(f"Flat NN  Accuracy : {flat_acc:.4f}")
print(f"CNN      Accuracy : {cnn_acc:.4f}")
print("======================================\n")

# Plot training accuracy comparison
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(flat_history.history['accuracy'], label='Flat NN Train')
plt.plot(flat_history.history['val_accuracy'], label='Flat NN Val')
plt.title('Flat NN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(cnn_history.history['accuracy'], label='CNN Train')
plt.plot(cnn_history.history['val_accuracy'], label='CNN Val')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()


transfer_train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    horizontal_flip=True,
    rotation_range=10,
    zoom_range=0.1
)

transfer_test_gen = ImageDataGenerator(rescale=1.0 / 255)

transfer_train = transfer_train_gen.flow_from_directory(
    os.path.join(DATASET_PATH, "train"),
    target_size=(96, 96),       # MobileNetV2 needs at least 96x96
    color_mode="rgb",           # MobileNetV2 expects RGB
    class_mode="categorical",
    batch_size=BATCH_SIZE
)

transfer_test = transfer_test_gen.flow_from_directory(
    os.path.join(DATASET_PATH, "test"),
    target_size=(96, 96),
    color_mode="rgb",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Load MobileNetV2 base (without top classification head)
base_model = keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,          # Remove final classification layer
    weights='imagenet'
)
base_model.trainable = False    # Freeze base: only train custom head

# Build full model
inputs = keras.Input(shape=(96, 96, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

transfer_model = keras.Model(inputs, outputs, name="MobileNetV2_Transfer")
transfer_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
transfer_model.summary()

# Callbacks: save best model + reduce LR on plateau
callbacks = [
    ModelCheckpoint("best_model.keras", monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
]

print("\n--- Training Transfer Model (Frozen Base) ---")
transfer_history = transfer_model.fit(
    transfer_train,
    epochs=EPOCHS_TRANSFER,
    validation_data=transfer_test,
    callbacks=callbacks
)

# --- Fine-tuning: Unfreeze top 20 layers ---
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False     # Keep earlier layers frozen

# Use lower learning rate for fine-tuning
transfer_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n--- Fine-tuning: Top 20 Layers Unfrozen ---")
finetune_history = transfer_model.fit(
    transfer_train,
    epochs=EPOCHS_TRANSFER,
    validation_data=transfer_test,
    callbacks=callbacks
)

transfer_loss, transfer_acc = transfer_model.evaluate(transfer_test)
print(f"\nMobileNetV2 Transfer Learning Test Accuracy: {transfer_acc:.4f}")


print("\n========================================")
print("         FINAL MODEL SUMMARY           ")
print("========================================")
print(f"  Flat NN Accuracy     : {flat_acc:.4f}")
print(f"  CNN Accuracy         : {cnn_acc:.4f}")
print(f"  MobileNetV2 Accuracy : {transfer_acc:.4f}")
print("========================================")
print("Best model saved as: best_model.keras")