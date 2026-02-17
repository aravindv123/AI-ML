"""
Configuration file for Emotion Detection Project
Contains all hyperparameters and settings
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
HAARCASCADE_DIR = os.path.join(BASE_DIR, 'haarcascades')

# Dataset Paths
FER2013_CSV = os.path.join(DATA_DIR, 'fer2013.csv')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# Model Paths
MODEL_PATH = os.path.join(MODEL_DIR, 'emotion_model.h5')
MODEL_WEIGHTS_PATH = os.path.join(MODEL_DIR, 'emotion_model_weights.h5')
TRAINING_HISTORY_PATH = os.path.join(MODEL_DIR, 'training_history.png')

# Haar Cascade Path
HAAR_CASCADE_PATH = os.path.join(HAARCASCADE_DIR, 'haarcascade_frontalface_default.xml')

# Emotion Labels
EMOTION_LABELS = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Sad',
    5: 'Surprise',
    6: 'Neutral'
}

NUM_CLASSES = len(EMOTION_LABELS)

# Image Parameters
IMG_HEIGHT = 48
IMG_WIDTH = 48
IMG_CHANNELS = 1  # Grayscale
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)

# Training Hyperparameters
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Data Augmentation Parameters
ROTATION_RANGE = 20
WIDTH_SHIFT_RANGE = 0.2
HEIGHT_SHIFT_RANGE = 0.2
ZOOM_RANGE = 0.2
HORIZONTAL_FLIP = True

# Model Architecture Parameters
DROPOUT_RATE_1 = 0.25
DROPOUT_RATE_2 = 0.5

# Early Stopping Parameters
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5

# Real-time Detection Parameters
WEBCAM_INDEX = 0
FACE_DETECTION_SCALE_FACTOR = 1.3
FACE_DETECTION_MIN_NEIGHBORS = 5
FACE_DETECTION_MIN_SIZE = (30, 30)

# Display Parameters
FONT = 1  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
FONT_THICKNESS = 2
BOX_COLOR = (0, 255, 0)  # Green
TEXT_COLOR = (255, 255, 255)  # White

# Random Seed for Reproducibility
RANDOM_SEED = 42
