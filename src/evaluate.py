"""
Model Evaluation Script
Evaluate trained model on test dataset
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def load_test_data():
    """
    Load test dataset
    
    Returns:
        ImageDataGenerator: Test data generator
    """
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=False
    )
    
    return test_generator


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.close()


def evaluate_model():
    """
    Evaluate the trained model on test dataset
    """
    print("="*70)
    print("MODEL EVALUATION")
    print("="*70)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"✗ Model not found at {MODEL_PATH}")
        print("Please train the model first:")
        print("  python src/train.py")
        sys.exit(1)
    
    # Load model
    print(f"\nLoading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)
    print("✓ Model loaded successfully")
    
    # Load test data
    print("\nLoading test dataset...")
    test_generator = load_test_data()
    print(f"✓ Test samples: {test_generator.samples}")
    
    # Get class names
    class_names = list(test_generator.class_indices.keys())
    print(f"✓ Classes: {class_names}")
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
    
    print(f"\n{'='*70}")
    print("TEST RESULTS")
    print(f"{'='*70}")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"{'='*70}\n")
    
    # Get predictions
    print("Generating predictions...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Get true labels
    true_classes = test_generator.classes
    
    # Classification report
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    report = classification_report(
        true_classes, 
        predicted_classes, 
        target_names=class_names,
        digits=4
    )
    print(report)
    
    # Confusion matrix
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Save confusion matrix plot
    cm_path = os.path.join(MODEL_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(cm, class_names, cm_path)
    
    # Per-class accuracy
    print("\n" + "="*70)
    print("PER-CLASS ACCURACY")
    print("="*70)
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    for i, class_name in enumerate(class_names):
        print(f"  {class_name:10s}: {class_accuracy[i]:.4f} ({class_accuracy[i]*100:.2f}%)")
    print("="*70)
    
    # Save results to file
    results_path = os.path.join(MODEL_DIR, 'evaluation_results.txt')
    with open(results_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("MODEL EVALUATION RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n\n")
        f.write("="*70 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("="*70 + "\n")
        f.write(report)
        f.write("\n" + "="*70 + "\n")
        f.write("PER-CLASS ACCURACY\n")
        f.write("="*70 + "\n")
        for i, class_name in enumerate(class_names):
            f.write(f"{class_name:10s}: {class_accuracy[i]:.4f} ({class_accuracy[i]*100:.2f}%)\n")
        f.write("="*70 + "\n")
    
    print(f"\n✓ Results saved to {results_path}")
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print("\nNext step:")
    print("  Run real-time detection: python src/real_time_detection.py")


if __name__ == "__main__":
    evaluate_model()
