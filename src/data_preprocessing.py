"""
Data Preprocessing for FER2013 Dataset
Downloads, extracts, and organizes the dataset
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import cv2

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def download_fer2013():
    """
    Download FER2013 dataset using Kaggle API
    """
    try:
        import kaggle
        
        print("Downloading FER2013 dataset from Kaggle...")
        kaggle.api.dataset_download_files(
            'msambare/fer2013',
            path=DATA_DIR,
            unzip=True
        )
        print(f"✓ Dataset downloaded to {DATA_DIR}")
        
    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        print("\nPlease download manually:")
        print("1. Go to https://www.kaggle.com/datasets/msambare/fer2013")
        print("2. Download the dataset")
        print(f"3. Extract fer2013.csv to {DATA_DIR}")
        sys.exit(1)


def load_fer2013_csv():
    """
    Load FER2013 CSV file
    
    Returns:
        pandas.DataFrame: Dataset
    """
    if not os.path.exists(FER2013_CSV):
        print(f"FER2013 CSV not found at {FER2013_CSV}")
        print("Attempting to download...")
        download_fer2013()
    
    print(f"Loading dataset from {FER2013_CSV}...")
    df = pd.read_csv(FER2013_CSV)
    print(f"✓ Loaded {len(df)} samples")
    
    return df


def parse_pixels(pixel_string):
    """
    Convert pixel string to numpy array
    
    Args:
        pixel_string: Space-separated pixel values
    
    Returns:
        numpy.ndarray: Image array (48, 48)
    """
    pixels = np.array(pixel_string.split(), dtype='uint8')
    image = pixels.reshape(IMG_HEIGHT, IMG_WIDTH)
    return image


def save_images_to_folders(df):
    """
    Save images to organized folder structure
    
    Args:
        df: DataFrame with columns ['emotion', 'pixels', 'Usage']
    """
    print("\nOrganizing images into folders...")
    
    # Create emotion subdirectories
    for usage in ['Training', 'PublicTest', 'PrivateTest']:
        if usage == 'Training':
            base_dir = TRAIN_DIR
        elif usage == 'PublicTest':
            base_dir = VAL_DIR
        else:
            base_dir = TEST_DIR
        
        for emotion_idx in range(NUM_CLASSES):
            emotion_name = EMOTION_LABELS[emotion_idx]
            emotion_dir = os.path.join(base_dir, emotion_name)
            os.makedirs(emotion_dir, exist_ok=True)
    
    # Save images
    counters = {'Training': {}, 'PublicTest': {}, 'PrivateTest': {}}
    
    for idx, row in df.iterrows():
        emotion = int(row['emotion'])
        pixels = row['pixels']
        usage = row['Usage']
        
        # Parse pixels
        image = parse_pixels(pixels)
        
        # Determine directory
        if usage == 'Training':
            base_dir = TRAIN_DIR
        elif usage == 'PublicTest':
            base_dir = VAL_DIR
        else:
            base_dir = TEST_DIR
        
        # Get emotion name
        emotion_name = EMOTION_LABELS[emotion]
        
        # Create filename
        if emotion not in counters[usage]:
            counters[usage][emotion] = 0
        counters[usage][emotion] += 1
        
        filename = f"{emotion_name}_{counters[usage][emotion]:05d}.png"
        filepath = os.path.join(base_dir, emotion_name, filename)
        
        # Save image
        Image.fromarray(image).save(filepath)
        
        # Progress indicator
        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(df)} images...")
    
    print(f"✓ All images saved successfully")
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"{'='*60}")
    for usage, base_dir in [('Training', TRAIN_DIR), 
                             ('Validation', VAL_DIR), 
                             ('Test', TEST_DIR)]:
        print(f"\n{usage} Set:")
        total = 0
        for emotion_idx in range(NUM_CLASSES):
            emotion_name = EMOTION_LABELS[emotion_idx]
            emotion_dir = os.path.join(base_dir, emotion_name)
            count = len(os.listdir(emotion_dir)) if os.path.exists(emotion_dir) else 0
            print(f"  {emotion_name:10s}: {count:5d} images")
            total += count
        print(f"  {'Total':10s}: {total:5d} images")
    print(f"{'='*60}")


def verify_dataset():
    """
    Verify dataset is properly organized
    """
    print("\nVerifying dataset...")
    
    all_good = True
    
    for split_name, split_dir in [('Training', TRAIN_DIR), 
                                   ('Validation', VAL_DIR), 
                                   ('Test', TEST_DIR)]:
        if not os.path.exists(split_dir):
            print(f"✗ {split_name} directory not found: {split_dir}")
            all_good = False
            continue
        
        for emotion_idx in range(NUM_CLASSES):
            emotion_name = EMOTION_LABELS[emotion_idx]
            emotion_dir = os.path.join(split_dir, emotion_name)
            
            if not os.path.exists(emotion_dir):
                print(f"✗ {emotion_name} directory not found in {split_name}")
                all_good = False
            else:
                count = len(os.listdir(emotion_dir))
                if count == 0:
                    print(f"⚠ Warning: No images in {split_name}/{emotion_name}")
    
    if all_good:
        print("✓ Dataset verification passed!")
    else:
        print("✗ Dataset verification failed!")
    
    return all_good


def main():
    """
    Main preprocessing pipeline
    """
    print("="*60)
    print("FER2013 Dataset Preprocessing")
    print("="*60)
    
    # Create directories
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Load dataset
    df = load_fer2013_csv()
    
    # Display dataset info
    print(f"\nDataset Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nEmotion Distribution:")
    print(df['emotion'].value_counts().sort_index())
    
    # Save images to folders
    save_images_to_folders(df)
    
    # Verify dataset
    verify_dataset()
    
    print("\n" + "="*60)
    print("Preprocessing Complete!")
    print("="*60)
    print(f"\nDataset Location:")
    print(f"  Training:   {TRAIN_DIR}")
    print(f"  Validation: {VAL_DIR}")
    print(f"  Test:       {TEST_DIR}")
    print(f"\nYou can now train the model using: python src/train.py")


if __name__ == "__main__":
    main()
