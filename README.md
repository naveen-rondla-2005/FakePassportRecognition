<<<<<<< HEAD
# Fake-Passport-Detection
=======
# Full Passport Information Extraction System

## 🎓 College Mini-Project

A hybrid computer vision system that extracts **all passport information** using EAST text detector, OpenCV preprocessing, Tesseract OCR, regex field parsing, and ICAO MRZ validation.

---

## 📋 Extracted Information

This system extracts the following fields from passport images:

✅ **Name** (First name + Surname)  
✅ **Passport Number**  
✅ **Date of Birth**  
✅ **Date of Issue**  
✅ **Date of Expiry**  
✅ **Nationality**  
✅ **Gender**  
✅ **Place of Birth** (if present)  
✅ **Issuing Authority** (if present)  
✅ **MRZ Lines** (Machine Readable Zone)  
✅ **Face Crop** (optional)  

---

## 🚀 Quick Start Guide

### Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install opencv-python numpy pytesseract imutils
```

2. **Install Tesseract OCR:**
- **macOS:** `brew install tesseract`
- **Windows:** Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux:** `sudo apt-get install tesseract-ocr`

3. **Download EAST model:**
Download `frozen_east_text_detection.pb` from:
[https://github.com/oyetripathi/MRZ-Detection/blob/main/frozen_east_text_detection.pb](https://github.com/oyetripathi/MRZ-Detection/blob/main/frozen_east_text_detection.pb)

Place it in the same directory as the Python scripts.

---

### Usage

**Run the full extraction system:**
```bash
python passport_extraction.py
```

**Run basic MRZ-only extraction:**
```bash
python mrz_extraction.py
```

Edit the `passport_image` variable in the script to point to your passport image.

---

## 📁 Project Files

- **MRZ_Extraction_Project.md** - Complete project documentation
- **passport_extraction.py** - Full passport information extraction (⭐ Main file)
- **mrz_extraction.py** - Basic MRZ-only extraction
- **requirements.txt** - Python dependencies
- **README.md** - This file

---

## 🔄 System Pipeline

```
Input Passport Image
   ↓
OpenCV Preprocessing (CLAHE, filtering, sharpening)
   ↓
EAST Text Detection (all regions)
   ↓
Tesseract OCR Extraction
   ↓
Regex Field Parsing (Name, Passport #, Dates, etc.)
   ↓
MRZ Validation (ICAO check digits)
   ↓
Face Detection (Haar Cascade)
   ↓
Final Output (JSON + Annotated Image)
```

---

## ✨ Features

✅ **Extracts all passport fields** (not just MRZ)  
✅ **Works on CPU** (no GPU required)  
✅ **Handles poor quality images** (blur, shadows, low light)  
✅ **ICAO check digit validation** (detects fake passports)  
✅ **Regex pattern matching** (robust field extraction)  
✅ **Face detection & cropping**  
✅ **Visual output** with annotated bounding boxes  
✅ **Student-friendly code** with clear comments  
✅ **Fast processing** (<5 seconds per image)  

---

## 📊 Sample Output

```
==================================================================
EXTRACTED PASSPORT INFORMATION
==================================================================

Field                     Value                                    
-----------------------------------------------------------------
Name                      RAHUL KUMAR                              
Passport Number           Z1234567                                 
Nationality               IND                                      
Date Of Birth             01/05/1990                               
Gender                    M                                        
Date Of Expiry            01/01/2030                               

==================================================================
MRZ Validation: ✓ VALID
==================================================================
```

---

## 🎓 Author

**College Mini-Project:** Full Passport Information Extraction System  
**Created:** December 2025  
**Technology:** Python, OpenCV, Tesseract OCR, EAST Detector
>>>>>>> 6b6cc22 (Initial commit: Fake Passport Detection project with MRZ extraction特别注意：这个项目包含完整的护照MRZ（机器可读区）检测和OCR功能，包括多种图像处理技术、批量测试功能和详细的文档。)
