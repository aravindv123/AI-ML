"""
Real-Time Emotion Detection from Webcam
Detects faces and classifies emotions in real-time
"""

import os
import sys
import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from src.utils import (
    load_haar_cascade, 
    detect_faces, 
    preprocess_face_for_model,
    get_emotion_label,
    draw_emotion_overlay
)


class EmotionDetector:
    """Real-time emotion detection class"""
    
    def __init__(self, model_path=MODEL_PATH):
        """
        Initialize emotion detector
        
        Args:
            model_path: Path to trained model
        """
        print("Initializing Emotion Detector...")
        
        # Load model
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}\n"
                "Please train the model first: python src/train.py"
            )
        
        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path)
        print("✓ Model loaded successfully")
        
        # Load face detector
        print("Loading face detector...")
        self.face_cascade = load_haar_cascade()
        print("✓ Face detector loaded successfully")
        
        # Initialize webcam
        print(f"Initializing webcam (index: {WEBCAM_INDEX})...")
        self.cap = cv2.VideoCapture(WEBCAM_INDEX)
        
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open webcam at index {WEBCAM_INDEX}\n"
                "Try changing WEBCAM_INDEX in config.py"
            )
        
        print("✓ Webcam initialized successfully")
        
        # FPS calculation
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        print("\n" + "="*70)
        print("Emotion Detector Ready!")
        print("="*70)
        print("Controls:")
        print("  Press 'q' to quit")
        print("="*70 + "\n")
    
    def predict_emotion(self, face_image):
        """
        Predict emotion from face image
        
        Args:
            face_image: Cropped face image (BGR)
        
        Returns:
            tuple: (emotion_label, confidence)
        """
        # Preprocess face
        preprocessed = preprocess_face_for_model(face_image)
        
        # Predict
        predictions = self.model.predict(preprocessed, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        confidence = predictions[0][emotion_idx] * 100
        
        # Get emotion label
        emotion_label = get_emotion_label(emotion_idx)
        
        return emotion_label, confidence
    
    def update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        
        if elapsed_time > 1.0:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
    
    def run(self):
        """Run real-time emotion detection"""
        try:
            while True:
                # Read frame
                ret, frame = self.cap.read()
                
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Detect faces
                faces = detect_faces(frame, self.face_cascade)
                
                # Process each face
                for (x, y, w, h) in faces:
                    # Extract face region
                    face_roi = frame[y:y+h, x:x+w]
                    
                    try:
                        # Predict emotion
                        emotion, confidence = self.predict_emotion(face_roi)
                        
                        # Draw overlay
                        frame = draw_emotion_overlay(
                            frame, x, y, w, h, emotion, confidence
                        )
                    except Exception as e:
                        print(f"Error processing face: {e}")
                
                # Update FPS
                self.update_fps()
                
                # Display FPS
                cv2.putText(
                    frame,
                    f"FPS: {self.fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                
                # Display number of faces
                cv2.putText(
                    frame,
                    f"Faces: {len(faces)}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                
                # Show frame
                cv2.imshow('Real-Time Emotion Detection', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nQuitting...")
                    break
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            print("✓ Cleanup complete")


def main():
    """Main function"""
    try:
        # Create detector
        detector = EmotionDetector()
        
        # Run detection
        detector.run()
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
