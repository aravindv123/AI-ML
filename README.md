# Real-Time Emotion Detection from Facial Expressions

A deep learning project that detects emotions from facial expressions in real-time using a Convolutional Neural Network (CNN) trained on the FER2013 dataset.

## 🎯 Project Overview

This project implements an end-to-end emotion detection system that:
- Trains a CNN model on the FER2013 dataset
- Detects faces using OpenCV Haar Cascades
- Classifies emotions in real-time from webcam feed
- Displays emotion labels as text overlays

### Emotion Classes
The system can detect 7 different emotions:
- 😠 Angry
- 🤢 Disgust
- 😨 Fear
- 😊 Happy
- 😢 Sad
- 😲 Surprise
- 😐 Neutral

## 📋 Requirements

- Python 3.8 or higher
- Webcam (for real-time detection)
- (Optional) GPU for faster training

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd ARAVINDPROJECT
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Haar Cascade File

The Haar Cascade file for face detection will be automatically downloaded when you run the scripts. Alternatively, you can manually download it:

```bash
# Create directory
mkdir haarcascades

# Download from OpenCV GitHub
# Place haarcascade_frontalface_default.xml in the haarcascades/ folder
```

## 📊 Dataset Setup

### Option 1: Using Kaggle API (Recommended)

1. Create a Kaggle account at [kaggle.com](https://www.kaggle.com)
2. Go to Account Settings → API → Create New API Token
3. This downloads `kaggle.json` file
4. Place it in:
   - Windows: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
   - macOS/Linux: `~/.kaggle/kaggle.json`

5. Run the preprocessing script:
```bash
python src/data_preprocessing.py
```

### Option 2: Manual Download

1. Download FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
2. Extract and place `fer2013.csv` in the `data/` folder
3. Run preprocessing:
```bash
python src/data_preprocessing.py
```

## 🏋️ Training the Model

### Quick Training (2 epochs for testing)
```bash
python src/train.py --epochs 2 --batch_size 32
```

### Full Training (Recommended)
```bash
python src/train.py
```

Training parameters (can be modified in `config.py`):
- **Epochs**: 50
- **Batch Size**: 64
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Loss Function**: Categorical Cross-Entropy

Expected training time:
- With GPU: 30-60 minutes
- Without GPU: 1-3 hours

## 📈 Model Evaluation

After training, evaluate the model on test data:

```bash
python src/evaluate.py
```

This will display:
- Overall accuracy
- Precision, Recall, F1-Score for each emotion
- Confusion matrix visualization

Expected performance:
- **Accuracy**: 60-70% (typical for FER2013 dataset)

## 🎥 Real-Time Emotion Detection

Run the real-time detection system:

```bash
python src/real_time_detection.py
```

**Controls**:
- Press `q` to quit
- The system will:
  - Detect faces in the webcam feed
  - Draw green bounding boxes around detected faces
  - Display the predicted emotion above each face
  - Show FPS (frames per second) in the corner

## 📁 Project Structure

```
ARAVINDPROJECT/
├── data/                          # Dataset directory
│   ├── fer2013.csv               # Raw FER2013 dataset
│   ├── train/                    # Training images (organized by emotion)
│   ├── validation/               # Validation images
│   └── test/                     # Test images
├── models/                        # Saved models
│   ├── emotion_model.h5          # Trained model
│   └── training_history.png      # Training curves
├── haarcascades/                  # Face detection
│   └── haarcascade_frontalface_default.xml
├── src/                           # Source code
│   ├── data_preprocessing.py     # Data preparation
│   ├── model.py                  # CNN architecture
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Model evaluation
│   ├── real_time_detection.py    # Webcam detection
│   └── utils.py                  # Utility functions
├── config.py                      # Configuration settings
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 🧠 Model Architecture

The CNN model consists of:

```
Input (48x48x1 grayscale image)
    ↓
Conv2D (32 filters) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Conv2D (64 filters) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Conv2D (128 filters) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Conv2D (256 filters) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Flatten
    ↓
Dense (512 units) → BatchNorm → ReLU → Dropout(0.5)
    ↓
Dense (7 units, Softmax) → Output (7 emotion classes)
```

**Total Parameters**: ~2.5 million

## 🔧 Troubleshooting

### Issue: Webcam not detected
- Check if webcam is connected and working
- Try changing `WEBCAM_INDEX` in `config.py` (try 0, 1, or 2)

### Issue: Low FPS during real-time detection
- Close other applications using the webcam
- Reduce image processing resolution
- Use a GPU for inference

### Issue: Low accuracy
- Train for more epochs
- Try data augmentation adjustments
- Ensure dataset is properly preprocessed

### Issue: Kaggle API not working
- Verify `kaggle.json` is in the correct location
- Check file permissions (should be readable)
- Manually download dataset as alternative

## 🎯 Future Improvements

- [ ] Add support for multiple face detection
- [ ] Implement emotion intensity scoring
- [ ] Add video file processing
- [ ] Create web interface using Flask/Streamlit
- [ ] Improve model with transfer learning (VGG, ResNet)
- [ ] Add emotion history tracking over time
- [ ] Implement real-time emotion analytics dashboard

## 📚 References

- **Dataset**: [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- **Paper**: "Challenges in Representation Learning: A report on three machine learning contests" (ICML 2013)
- **OpenCV Documentation**: [Face Detection](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html)

## 📝 License

This project is for educational purposes. The FER2013 dataset has its own license terms on Kaggle.

## 👨‍💻 Author

Created as part of a computer vision and deep learning project.

---

**Happy Coding! 🚀**
