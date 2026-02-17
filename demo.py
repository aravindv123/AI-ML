"""
Demo Script - Test Emotion Detection Components
Run this to verify everything is working before full training
"""

import os
import sys
import numpy as np

print("="*70)
print("EMOTION DETECTION - SYSTEM CHECK")
print("="*70)

# Test 1: Import dependencies
print("\n[1/6] Testing Dependencies...")
try:
    import cv2
    import tensorflow as tf
    from tensorflow.keras import __version__ as keras_version
    import pandas as pd
    import matplotlib
    import sklearn
    
    print(f"  ✓ OpenCV: {cv2.__version__}")
    print(f"  ✓ TensorFlow: {tf.__version__}")
    print(f"  ✓ Keras: {keras_version}")
    print(f"  ✓ Pandas: {pd.__version__}")
    print(f"  ✓ Scikit-learn: {sklearn.__version__}")
except ImportError as e:
    print(f"  ✗ Error: {e}")
    print("\nPlease install dependencies: pip install -r requirements.txt")
    sys.exit(1)

# Test 2: Check configuration
print("\n[2/6] Testing Configuration...")
try:
    from config import *
    print(f"  ✓ Image size: {IMG_SIZE}")
    print(f"  ✓ Number of classes: {NUM_CLASSES}")
    print(f"  ✓ Emotion labels: {list(EMOTION_LABELS.values())}")
    print(f"  ✓ Batch size: {BATCH_SIZE}")
    print(f"  ✓ Epochs: {EPOCHS}")
except Exception as e:
    print(f"  ✗ Error: {e}")
    sys.exit(1)

# Test 3: Test utilities
print("\n[3/6] Testing Utility Functions...")
try:
    from src.utils import load_haar_cascade, create_directories, get_emotion_label
    
    # Create directories
    create_directories()
    print("  ✓ Directories created")
    
    # Load Haar Cascade
    face_cascade = load_haar_cascade()
    print("  ✓ Haar Cascade loaded")
    
    # Test emotion labels
    test_label = get_emotion_label(3)
    print(f"  ✓ Emotion label test: {test_label}")
    
except Exception as e:
    print(f"  ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test model creation
print("\n[4/6] Testing Model Architecture...")
try:
    from src.model import create_emotion_model, compile_model
    
    model = create_emotion_model()
    model = compile_model(model)
    
    total_params = model.count_params()
    print(f"  ✓ Model created successfully")
    print(f"  ✓ Total parameters: {total_params:,}")
    print(f"  ✓ Input shape: {model.input_shape}")
    print(f"  ✓ Output shape: {model.output_shape}")
    
except Exception as e:
    print(f"  ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Test webcam
print("\n[5/6] Testing Webcam Access...")
try:
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"  ✓ Webcam accessible (index: {WEBCAM_INDEX})")
            print(f"  ✓ Frame shape: {frame.shape}")
        else:
            print(f"  ⚠ Webcam opened but couldn't read frame")
        cap.release()
    else:
        print(f"  ⚠ Webcam not accessible at index {WEBCAM_INDEX}")
        print(f"    Try changing WEBCAM_INDEX in config.py")
        
except Exception as e:
    print(f"  ⚠ Webcam test failed: {e}")

# Test 6: Check dataset
print("\n[6/6] Checking Dataset...")
if os.path.exists(FER2013_CSV):
    print(f"  ✓ FER2013 CSV found at {FER2013_CSV}")
elif os.path.exists(TRAIN_DIR) and os.listdir(TRAIN_DIR):
    print(f"  ✓ Processed dataset found at {TRAIN_DIR}")
else:
    print(f"  ⚠ Dataset not found")
    print(f"    Run: python src/data_preprocessing.py")

# Summary
print("\n" + "="*70)
print("SYSTEM CHECK COMPLETE!")
print("="*70)

print("\n📋 Next Steps:")
print("\n1. Download Dataset:")
print("   python src/data_preprocessing.py")

print("\n2. Train Model (Quick Test):")
print("   python src/train.py --epochs 2")

print("\n3. Train Model (Full):")
print("   python src/train.py")

print("\n4. Evaluate Model:")
print("   python src/evaluate.py")

print("\n5. Run Real-Time Detection:")
print("   python src/real_time_detection.py")

print("\n" + "="*70)
print("✓ All systems ready!")
print("="*70 + "\n")
