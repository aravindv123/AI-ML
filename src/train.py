"""
Training Script for Emotion Detection Model
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from src.model import create_emotion_model, compile_model, get_callbacks


def set_seed(seed=RANDOM_SEED):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_data_generators():
    """
    Create data generators with augmentation for training
    
    Returns:
        tuple: (train_generator, val_generator)
    """
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=ROTATION_RANGE,
        width_shift_range=WIDTH_SHIFT_RANGE,
        height_shift_range=HEIGHT_SHIFT_RANGE,
        zoom_range=ZOOM_RANGE,
        horizontal_flip=HORIZONTAL_FLIP,
        fill_mode='nearest'
    )
    
    # Validation data generator (only rescaling)
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=True
    )
    
    # Load validation data
    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator


def plot_training_history(history, save_path=TRAINING_HISTORY_PATH):
    """
    Plot and save training history
    
    Args:
        history: Keras training history
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training history saved to {save_path}")
    plt.close()


def train_model(epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    Train the emotion detection model
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    print("="*70)
    print("EMOTION DETECTION MODEL TRAINING")
    print("="*70)
    
    # Set random seed
    set_seed()
    
    # Create directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Check if dataset exists
    if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
        print("✗ Dataset not found!")
        print("Please run data preprocessing first:")
        print("  python src/data_preprocessing.py")
        sys.exit(1)
    
    # Create data generators
    print("\nLoading dataset...")
    train_generator, val_generator = create_data_generators()
    
    print(f"\n✓ Training samples: {train_generator.samples}")
    print(f"✓ Validation samples: {val_generator.samples}")
    print(f"✓ Number of classes: {train_generator.num_classes}")
    print(f"✓ Class indices: {train_generator.class_indices}")
    
    # Create model
    print("\nCreating model...")
    model = create_emotion_model()
    model = compile_model(model)
    
    print("\nModel Summary:")
    model.summary()
    
    # Get callbacks
    callbacks = get_callbacks()
    
    # Training configuration
    print(f"\n{'='*70}")
    print("Training Configuration:")
    print(f"{'='*70}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Optimizer: Adam")
    print(f"  Loss Function: Categorical Cross-Entropy")
    print(f"{'='*70}\n")
    
    # Train model
    print("Starting training...\n")
    
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\n✓ Model saved to {MODEL_PATH}")
    
    # Plot training history
    plot_training_history(history)
    
    # Display final results
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"  Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"  Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"  Final Training Loss: {history.history['loss'][-1]:.4f}")
    print(f"  Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
    print(f"{'='*70}\n")
    
    print("Next steps:")
    print("  1. Evaluate model: python src/evaluate.py")
    print("  2. Run real-time detection: python src/real_time_detection.py")
    
    return history


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Emotion Detection Model')
    parser.add_argument('--epochs', type=int, default=EPOCHS, 
                        help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    
    args = parser.parse_args()
    
    # Train model
    train_model(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
