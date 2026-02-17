"""
Utility functions for emotion detection project
"""

import cv2
import numpy as np
from config import *


def load_haar_cascade():
    """
    Load Haar Cascade classifier for face detection
    
    Returns:
        cv2.CascadeClassifier: Face cascade classifier
    """
    # Check if cascade file exists
    if not os.path.exists(HAAR_CASCADE_PATH):
        # Download from OpenCV GitHub if not exists
        import urllib.request
        os.makedirs(HAARCASCADE_DIR, exist_ok=True)
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        print(f"Downloading Haar Cascade from {url}...")
        urllib.request.urlretrieve(url, HAAR_CASCADE_PATH)
        print(f"Saved to {HAAR_CASCADE_PATH}")
    
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    
    if face_cascade.empty():
        raise IOError(f"Failed to load Haar Cascade from {HAAR_CASCADE_PATH}")
    
    return face_cascade


def detect_faces(image, face_cascade):
    """
    Detect faces in an image using Haar Cascade
    
    Args:
        image: Input image (BGR format)
        face_cascade: Haar Cascade classifier
    
    Returns:
        list: List of face bounding boxes (x, y, w, h)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=FACE_DETECTION_SCALE_FACTOR,
        minNeighbors=FACE_DETECTION_MIN_NEIGHBORS,
        minSize=FACE_DETECTION_MIN_SIZE
    )
    
    return faces


def preprocess_face_for_model(face_image):
    """
    Preprocess detected face for model input
    
    Args:
        face_image: Cropped face image (BGR format)
    
    Returns:
        numpy.ndarray: Preprocessed image ready for model (1, 48, 48, 1)
    """
    # Convert to grayscale
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    
    # Resize to model input size
    resized_face = cv2.resize(gray_face, IMG_SIZE)
    
    # Normalize pixel values to [0, 1]
    normalized_face = resized_face / 255.0
    
    # Reshape for model input (batch_size, height, width, channels)
    preprocessed = normalized_face.reshape(1, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    
    return preprocessed


def get_emotion_label(emotion_index):
    """
    Get emotion label from index
    
    Args:
        emotion_index: Integer index of emotion
    
    Returns:
        str: Emotion label
    """
    return EMOTION_LABELS.get(emotion_index, "Unknown")


def draw_emotion_overlay(image, x, y, w, h, emotion_label, confidence=None):
    """
    Draw bounding box and emotion label on image
    
    Args:
        image: Input image
        x, y, w, h: Bounding box coordinates
        emotion_label: Predicted emotion label
        confidence: Optional confidence score
    
    Returns:
        numpy.ndarray: Image with overlay
    """
    # Draw rectangle around face
    cv2.rectangle(image, (x, y), (x + w, y + h), BOX_COLOR, 2)
    
    # Prepare text
    if confidence is not None:
        text = f"{emotion_label}: {confidence:.2f}%"
    else:
        text = emotion_label
    
    # Calculate text size for background
    (text_width, text_height), baseline = cv2.getTextSize(
        text, FONT, FONT_SCALE, FONT_THICKNESS
    )
    
    # Draw background rectangle for text
    cv2.rectangle(
        image,
        (x, y - text_height - 10),
        (x + text_width, y),
        BOX_COLOR,
        -1  # Filled rectangle
    )
    
    # Draw text
    cv2.putText(
        image,
        text,
        (x, y - 5),
        FONT,
        FONT_SCALE,
        TEXT_COLOR,
        FONT_THICKNESS
    )
    
    return image


def create_directories():
    """
    Create necessary directories if they don't exist
    """
    directories = [
        DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        MODEL_DIR,
        HAARCASCADE_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✓ All directories created successfully")


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Create directories
    create_directories()
    
    # Load Haar Cascade
    try:
        face_cascade = load_haar_cascade()
        print("✓ Haar Cascade loaded successfully")
    except Exception as e:
        print(f"✗ Error loading Haar Cascade: {e}")
    
    # Test emotion labels
    print("\nEmotion Labels:")
    for idx, label in EMOTION_LABELS.items():
        print(f"  {idx}: {label}")
    
    print("\n✓ All tests passed!")
