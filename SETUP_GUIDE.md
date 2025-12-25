# Quick Test Setup

## ✅ Step 1: Dependencies Installed
All Python packages are installed in the virtual environment.

## ⏳ Step 2: Download EAST Model

Download the EAST text detection model:

**Download Link:**
```
https://github.com/oyetripathi/MRZ-Detection/raw/main/frozen_east_text_detection.pb
```

**Or use this command:**
```bash
curl -L -o frozen_east_text_detection.pb "https://github.com/oyetripathi/MRZ-Detection/raw/main/frozen_east_text_detection.pb"
```

**Save it to:** `/Users/deekshith/Projects/untitled folder 7/frozen_east_text_detection.pb`

## ⏳ Step 3: Get a Sample Passport Image

You have two options:

### Option A: Use a Test Passport Image
Search online for "sample passport image" or "test passport MRZ" and download one.

### Option B: Create a Test Image
I can help you find or create a test passport image.

### Option C: Use Your Own Passport
- Take a photo of your passport
- **IMPORTANT:** Blur or remove sensitive information before testing!
- Save as `passport_sample.jpg`

**Save it to:** `/Users/deekshith/Projects/untitled folder 7/passport_sample.jpg`

## 🚀 Step 4: Run the System

Once you have both files, run:

```bash
cd "/Users/deekshith/Projects/untitled folder 7"
source venv/bin/activate
python3 passport_extraction.py
```

## 📝 Expected Output

You should see:
```
Step 1: Loading passport image... ✓
Step 2: Preprocessing... ✓
Step 3: Loading EAST model... ✓
Step 4: Detecting text regions... ✓
Step 5: Extracting MRZ... ✓
Step 6: Extracting all text... ✓
Step 7: Parsing fields... ✓
Step 8: Validating MRZ... ✓
Step 9: Face detection... ✓

EXTRACTED PASSPORT INFORMATION
Field                     Value
---------------------------------
Name                      ...
Passport Number           ...
...
```

Plus generated files:
- `passport_annotated.jpg` - Image with boxes drawn
- `face_crop.jpg` - Extracted face (if detected)

## 🔧 Current Status

- ✅ Virtual environment created
- ✅ Dependencies installed (opencv-python, numpy, pytesseract, imutils)
- ⏳ EAST model - **Need to download**
- ⏳ Sample image - **Need to provide**
- ⚠️ Tesseract OCR - **May need to install** (`brew install tesseract`)

## 🆘 If You Get Errors

**"Tesseract not found":**
```bash
brew install tesseract
```

**"EAST model not found":**
Download using the link above.

**"Could not load image":**
Make sure `passport_sample.jpg` exists in the project folder.
