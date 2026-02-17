# Quick Start Guide - Emotion Detection Project

## 🚀 Quick Setup (5 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Set Up Kaggle API (for dataset download)
1. Create account at https://www.kaggle.com
2. Go to Account → API → Create New API Token
3. Place `kaggle.json` in:
   - Windows: `C:\Users\<YourUsername>\.kaggle\`
   - Mac/Linux: `~/.kaggle/`

### Step 3: Download and Prepare Dataset
```bash
python src/data_preprocessing.py
```
This will:
- Download FER2013 dataset from Kaggle
- Extract and organize images into train/val/test folders
- Takes ~5-10 minutes

### Step 4: Train the Model
```bash
# Quick test (2 epochs, ~5 minutes)
python src/train.py --epochs 2

# Full training (50 epochs, ~1-3 hours)
python src/train.py
```

### Step 5: Run Real-Time Detection
```bash
python src/real_time_detection.py
```
Press 'q' to quit

---

## 📊 Optional: Evaluate Model
```bash
python src/evaluate.py
```

---

## 🎯 Expected Results

- **Training Accuracy**: 65-75%
- **Validation Accuracy**: 60-70%
- **Test Accuracy**: 60-70%
- **Real-time FPS**: 15-30 FPS

---

## 🔧 Troubleshooting

**Webcam not working?**
- Edit `config.py` and change `WEBCAM_INDEX` to 1 or 2

**Kaggle API error?**
- Manually download from https://www.kaggle.com/datasets/msambare/fer2013
- Place `fer2013.csv` in `data/` folder

**Low accuracy?**
- This is normal for FER2013 (challenging dataset)
- Try training for more epochs

---

## 📁 Project Files

```
ARAVINDPROJECT/
├── config.py                      # All settings and hyperparameters
├── requirements.txt               # Dependencies
├── README.md                      # Full documentation
├── QUICKSTART.md                  # This file
└── src/
    ├── data_preprocessing.py      # Download & prepare dataset
    ├── model.py                   # CNN architecture
    ├── train.py                   # Train model
    ├── evaluate.py                # Evaluate model
    ├── real_time_detection.py     # Webcam detection
    └── utils.py                   # Helper functions
```

---

**That's it! You're ready to detect emotions! 🎉**
