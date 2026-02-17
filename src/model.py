"""
CNN Model Architecture for Emotion Detection
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from config import *


def create_emotion_model():
    """
    Create CNN model for emotion classification
    
    Architecture:
    - 4 Convolutional blocks with increasing filters (32, 64, 128, 256)
    - Batch Normalization for training stability
    - MaxPooling for spatial dimension reduction
    - Dropout for regularization
    - Dense layers for classification
    
    Returns:
        keras.Model: Compiled CNN model
    """
    
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)),
        
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(DROPOUT_RATE_1),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(DROPOUT_RATE_1),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(DROPOUT_RATE_1),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(DROPOUT_RATE_1),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(DROPOUT_RATE_2),
        
        # Output Layer
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


def compile_model(model, learning_rate=LEARNING_RATE):
    """
    Compile the model with optimizer, loss, and metrics
    
    Args:
        model: Keras model
        learning_rate: Learning rate for optimizer
    
    Returns:
        keras.Model: Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks():
    """
    Create callbacks for training
    
    Returns:
        list: List of Keras callbacks
    """
    callbacks = [
        # Save best model
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    return callbacks


if __name__ == "__main__":
    # Test model creation
    print("Creating emotion detection model...")
    
    # Set random seed for reproducibility
    tf.random.set_seed(RANDOM_SEED)
    
    # Create model
    model = create_emotion_model()
    
    # Compile model
    model = compile_model(model)
    
    # Display model summary
    print("\n" + "="*70)
    print("MODEL ARCHITECTURE")
    print("="*70)
    model.summary()
    
    # Display model parameters
    total_params = model.count_params()
    print(f"\n{'='*70}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Input Shape: ({IMG_HEIGHT}, {IMG_WIDTH}, {IMG_CHANNELS})")
    print(f"Output Classes: {NUM_CLASSES}")
    print(f"Emotion Labels: {list(EMOTION_LABELS.values())}")
    print(f"{'='*70}\n")
    
    print("✓ Model created and compiled successfully!")
