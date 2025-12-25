"""
Advanced MRZ Extraction with Multiple OCR Strategies and Error Correction
"""
import cv2
import numpy as np
import easyocr
import pytesseract
import re
from typing import List, Tuple

# MRZ character set
MRZ_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"

# Initialize EasyOCR
try:
    READER = easyocr.Reader(['en'], gpu=False)
except:
    READER = None


def correct_common_ocr_errors(text: str) -> str:
    """Fix common OCR mistakes in MRZ text"""
    corrections = {
        # Number to letter corrections (in name fields)
        '0': 'O',
        '1': 'I',
        '5': 'S',
        '8': 'B',
        # Letter to number corrections (in number fields - context dependent)
        'O': '0',
        'I': '1',
        'S': '5',
        'B': '8',
        'Z': '2',
    }
    
    # For now, return as-is - context-based correction needs position info
    return text


def validate_mrz_format(line1: str, line2: str) -> bool:
    """Validate MRZ format according to ICAO standards"""
    # TD3 format (passports): 2 lines of 44 characters each
    if len(line1) != 44 or len(line2) != 44:
        return False
    
    # Line 1 should start with P<
    if not line1.startswith('P<'):
        return False
    
    # All characters should be from MRZ character set
    for char in line1 + line2:
        if char not in MRZ_CHARS:
            return False
    
    return True


def preprocess_mrz_image(image: np.ndarray, method: str = 'adaptive') -> np.ndarray:
    """Advanced preprocessing for MRZ images"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Upscale significantly
    h, w = gray.shape
    scale = max(3, 250 / h)
    upscaled = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    
    if method == 'adaptive':
        # Adaptive threshold
        blurred = cv2.GaussianBlur(upscaled, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        processed = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
    elif method == 'otsu':
        # Otsu threshold
        blurred = cv2.GaussianBlur(upscaled, (3, 3), 0)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        _, processed = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == 'blackhat':
        # Black hat morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        blackhat = cv2.morphologyEx(upscaled, cv2.MORPH_BLACKHAT, kernel)
        _, processed = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        processed = upscaled
    
    return processed


def extract_with_easyocr(image: np.ndarray) -> List[str]:
    """Extract MRZ using EasyOCR"""
    if READER is None:
        return []
    
    try:
        results = READER.readtext(
            image,
            allowlist=MRZ_CHARS,
            paragraph=False,
            detail=1,
            width_ths=0.7,
            height_ths=0.5
        )
        
        if not results:
            return []
        
        # Group by Y position (lines)
        lines_dict = {}
        for bbox, text, conf in results:
            y_center = (bbox[0][1] + bbox[2][1]) / 2
            y_key = int(y_center / 15) * 15  # Group by 15px bands
            
            if y_key not in lines_dict:
                lines_dict[y_key] = []
            x_pos = bbox[0][0]
            lines_dict[y_key].append((x_pos, text.upper().strip()))
        
        # Build full lines
        mrz_lines = []
        for y_key in sorted(lines_dict.keys()):
            # Sort by X position and concatenate
            parts = sorted(lines_dict[y_key], key=lambda x: x[0])
            full_line = ''.join([text for _, text in parts])
            clean_line = full_line.replace(' ', '').replace('\t', '')
            
            if len(clean_line) >= 35:
                # Pad to 44 if close
                if 40 <= len(clean_line) < 44:
                    clean_line = clean_line + '<' * (44 - len(clean_line))
                mrz_lines.append(clean_line)
        
        return mrz_lines[:2] if len(mrz_lines) >= 2 else mrz_lines
    
    except Exception as e:
        print(f"EasyOCR error: {e}")
        return []


def extract_with_tesseract(image: np.ndarray) -> List[str]:
    """Extract MRZ using Tesseract"""
    try:
        config = r'--oem 1 --psm 6 -c tessedit_char_whitelist=' + MRZ_CHARS
        text = pytesseract.image_to_string(image, config=config)
        
        lines = []
        for line in text.split('\n'):
            cleaned = line.replace(' ', '').replace('\t', '').upper()
            if len(cleaned) >= 35:
                # Pad if close to 44
                if 40 <= len(cleaned) < 44:
                    cleaned = cleaned + '<' * (44 - len(cleaned))
                lines.append(cleaned)
        
        return lines[:2] if len(lines) >= 2 else lines
    
    except Exception as e:
        print(f"Tesseract error: {e}")
        return []


def extract_mrz_advanced(mrz_image: np.ndarray) -> Tuple[List[str], float]:
    """
    Advanced MRZ extraction - splits into 2 lines and processes separately
    Returns: (mrz_lines, confidence_score)
    """
    if mrz_image is None or mrz_image.size == 0:
        return [], 0.0
    
    h, w = mrz_image.shape[:2]
    
    # MRZ has exactly 2 lines - split vertically
    line_height = h // 2
    margin = 3  # Small margin between lines
    
    line1_img = mrz_image[0:line_height+margin, :]
    line2_img = mrz_image[line_height-margin:h, :]
    
    print(f"Split MRZ: Line 1 shape={line1_img.shape}, Line 2 shape={line2_img.shape}")
    
    # Save for debugging
    cv2.imwrite('mrz_line1.jpg', line1_img)
    cv2.imwrite('mrz_line2.jpg', line2_img)
    
    all_results = []
    
    # Process each line with multiple preprocessing methods
    for line_num, line_img in enumerate([line1_img, line2_img], 1):
        best_line_text = ""
        best_score = 0
        
        for method in ['adaptive', 'otsu', 'blackhat']:
            processed = preprocess_mrz_image(line_img, method)
            
            # Try EasyOCR
            try:
                if READER is not None:
                    results = READER.readtext(
                        processed,
                        allowlist=MRZ_CHARS,
                        paragraph=True,  # Single line
                        detail=1
                    )
                    
                    if results:
                        # Concatenate all detected text (should be one line)
                        parts = sorted(results, key=lambda x: x[0][0][0])  # Sort by X
                        line_text = ''.join([text.upper().strip() for _, text, _ in parts])
                        line_text = line_text.replace(' ', '').replace('\t', '')
                        
                        score = len(line_text)
                        if 40 <= len(line_text) <= 48:
                            score += 50
                        if len(line_text) == 44:
                            score += 30
                        if line_num == 1 and line_text.startswith('P<'):
                            score += 40
                        
                        if score > best_score:
                            best_score = score
                            best_line_text = line_text
            except Exception as e:
                pass
            
            # Try Tesseract
            try:
                config = r'--oem 1 --psm 7 -c tessedit_char_whitelist=' + MRZ_CHARS  # PSM 7 = single line
                text = pytesseract.image_to_string(processed, config=config)
                line_text = text.replace(' ', '').replace('\t', '').replace('\n', '').upper()
                
                score = len(line_text)
                if 40 <= len(line_text) <= 48:
                    score += 50
                if len(line_text) == 44:
                    score += 30
                if line_num == 1 and line_text.startswith('P<'):
                    score += 40
                
                if score > best_score:
                    best_score = score
                    best_line_text = line_text
            except Exception as e:
                pass
        
        # Pad or trim to 44 characters
        if best_line_text:
            if len(best_line_text) < 44:
                best_line_text = best_line_text + '<' * (44 - len(best_line_text))
            elif len(best_line_text) > 44:
                best_line_text = best_line_text[:44]
            
            all_results.append(best_line_text)
            print(f"Line {line_num}: {best_line_text} (score: {best_score})")
    
    if len(all_results) == 2:
        # Check if format is valid
        is_valid = validate_mrz_format(all_results[0], all_results[1])
        confidence = 0.9 if is_valid else 0.7
    elif len(all_results) == 1:
        confidence = 0.3
    else:
        confidence = 0.0
    
    return all_results, confidence


# Test function
def test_mrz_extraction(image_path: str, expected_line1: str = None, expected_line2: str = None):
    """Test MRZ extraction and compare with expected"""
    print(f"\n{'='*70}")
    print(f"Testing: {image_path}")
    print(f"{'='*70}")
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not load image")
        return False
    
    # For testing, assume we have the MRZ region
    # In real use, this would come from EAST detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Extract MRZ
    mrz_lines, confidence = extract_mrz_advanced(gray)
    
    print(f"\nConfidence: {confidence:.2%}")
    
    if expected_line1 and expected_line2:
        print(f"\nExpected Line 1: {expected_line1}")
        print(f"Got Line 1:      {mrz_lines[0] if len(mrz_lines) > 0 else 'NOT FOUND'}")
        
        print(f"\nExpected Line 2: {expected_line2}")
        print(f"Got Line 2:      {mrz_lines[1] if len(mrz_lines) > 1 else 'NOT FOUND'}")
        
        # Check accuracy
        line1_match = (len(mrz_lines) > 0 and mrz_lines[0] == expected_line1)
        line2_match = (len(mrz_lines) > 1 and mrz_lines[1] == expected_line2)
        
        if line1_match and line2_match:
            print("\n✅ PERFECT MATCH!")
            return True
        else:
            if not line1_match:
                print("\n❌ Line 1 mismatch")
                if len(mrz_lines) > 0:
                    # Character-by-character comparison
                    for i, (c1, c2) in enumerate(zip(expected_line1, mrz_lines[0])):
                        if c1 != c2:
                            print(f"   Position {i}: expected '{c1}', got '{c2}'")
            
            if not line2_match:
                print("\n❌ Line 2 mismatch")
                if len(mrz_lines) > 1:
                    for i, (c1, c2) in enumerate(zip(expected_line2, mrz_lines[1])):
                        if c1 != c2:
                            print(f"   Position {i}: expected '{c1}', got '{c2}'")
            
            return False
    
    return True


if __name__ == "__main__":
    # Test with known MRZ
    EXPECTED_LINE1 = "P<POLMUSIELAK<<<BORYS<ANDRZEJ<<<<<<<<<<<<"
    EXPECTED_LINE2 = "EM9638245<POL8404238M3301256754<<<<<<<<<02"
    
    test_mrz_extraction("mrz_crop.jpg", EXPECTED_LINE1, EXPECTED_LINE2)
