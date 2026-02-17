# How to Download kaggle.json

## Method 1: Get kaggle.json from Kaggle Website (Recommended)

### Step-by-Step Instructions:

1. **Go to Kaggle Website**
   - Open your browser and go to: https://www.kaggle.com

2. **Create Account or Login**
   - If you don't have an account, click "Register" and create one (free)
   - If you have an account, click "Sign In"

3. **Go to Account Settings**
   - Click on your profile picture (top right corner)
   - Select "Settings" from the dropdown menu
   - Or directly go to: https://www.kaggle.com/settings

4. **Create API Token**
   - Scroll down to the "API" section
   - Click the "Create New API Token" button
   - This will automatically download `kaggle.json` to your Downloads folder

5. **Move kaggle.json to the Correct Location**
   
   **On Windows (PowerShell):**
   ```powershell
   # Create .kaggle directory
   mkdir $env:USERPROFILE\.kaggle -Force
   
   # Move kaggle.json from Downloads
   Move-Item $env:USERPROFILE\Downloads\kaggle.json $env:USERPROFILE\.kaggle\kaggle.json -Force
   ```
   
   **Or manually:**
   - Create folder: `C:\Users\USER\.kaggle\`
   - Move `kaggle.json` from Downloads to `C:\Users\USER\.kaggle\`

6. **Verify Installation**
   ```bash
   # Check if file exists
   dir %USERPROFILE%\.kaggle\kaggle.json
   ```

---

## Method 2: Manual Dataset Download (No Kaggle API needed)

If you have trouble with the Kaggle API, you can download the dataset manually:

### Steps:

1. **Download Dataset Manually**
   - Go to: https://www.kaggle.com/datasets/msambare/fer2013
   - Click the "Download" button (you need to be logged in)
   - This downloads `fer2013.zip` or `archive.zip`

2. **Extract the Dataset**
   - Extract the downloaded zip file
   - Find `fer2013.csv` inside

3. **Place in Project**
   - Create folder: `C:\Users\USER\Desktop\ARAVINDPROJECT\data\`
   - Copy `fer2013.csv` to that folder

4. **Run Preprocessing**
   ```bash
   python src/data_preprocessing.py
   ```

---

## Quick Commands (After getting kaggle.json)

```powershell
# Create .kaggle directory
mkdir $env:USERPROFILE\.kaggle -Force

# Move kaggle.json from Downloads
Move-Item $env:USERPROFILE\Downloads\kaggle.json $env:USERPROFILE\.kaggle\kaggle.json -Force

# Verify it's there
dir $env:USERPROFILE\.kaggle\kaggle.json

# Now run preprocessing
python src/data_preprocessing.py
```

---

## Troubleshooting

### Issue: "kaggle.json not found"
- Make sure the file is at: `C:\Users\USER\.kaggle\kaggle.json`
- Check the filename is exactly `kaggle.json` (not `kaggle.json.txt`)

### Issue: "Permission denied"
- Run PowerShell as Administrator
- Or manually copy the file using File Explorer

### Issue: Can't download from Kaggle
- You need to accept the dataset's terms on the Kaggle website first
- Visit: https://www.kaggle.com/datasets/msambare/fer2013
- Click "Download" to accept terms

---

## What's in kaggle.json?

The file contains your Kaggle API credentials:
```json
{
  "username": "your_username",
  "key": "your_api_key"
}
```

**Keep this file private!** Don't share it or commit it to Git.

---

**After setting up kaggle.json, you can proceed with:**
```bash
python src/data_preprocessing.py
```
