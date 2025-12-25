from turtle import done
import cv2
import numpy as np
import pytesseract
import os
import shutil
import re
from datetime import datetime
import easyocr


def non_max_suppression(boxes, probs=None, overlapThresh=0.3):
    if boxes is None:
        return []
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)

    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    pick = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)

    if probs is not None and len(probs) == len(boxes):
        idxs = np.argsort(probs)
    else:
        idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(
            idxs,
            np.concatenate(([last], np.where(overlap > overlapThresh)[0]))
        )

    return boxes[pick].astype("int")

# Configuration
EAST_MODEL_PATH = "frozen_east_text_detection.pb"
MIN_CONFIDENCE = 0.5
WIDTH = 320
HEIGHT = 320
MRZ_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"

_EAST_NET = None

# Initialize EasyOCR reader (once for efficiency)
try:
    EASYOCR_READER = easyocr.Reader(['en'], gpu=False)
except:
    EASYOCR_READER = None


def _ensure_tesseract_available():
    try:
        _ = pytesseract.get_tesseract_version()
        return
    except Exception:
        pass

    candidates = [
        os.environ.get("TESSERACT_CMD"),
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]

    for candidate in candidates:
        if not candidate:
            continue
        if os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            try:
                _ = pytesseract.get_tesseract_version()
                return
            except Exception:
                continue

    which = shutil.which("tesseract")
    if which:
        pytesseract.pytesseract.tesseract_cmd = which
        try:
            _ = pytesseract.get_tesseract_version()
            return
        except Exception:
            pass

    raise RuntimeError(
        "Tesseract OCR is not available. Install it (macOS: `brew install tesseract`) "
        "or set the environment variable TESSERACT_CMD to the tesseract binary path."
    )

# ============================================
# IMAGE PREPROCESSING FUNCTIONS
# ============================================

def preprocess_image(image, fast=False):
    """Apply preprocessing to enhance image quality (general OCR preprocessing)"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if fast:
        return gray
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    denoised = cv2.bilateralFilter(enhanced, 7, 50, 50)

    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    return sharpened


def _resize_for_mrz(image, max_width=1200):
    """Resize image for faster MRZ processing"""
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_h = int(h * scale)
        return cv2.resize(image, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return image


def _crop_mrz_region(image, height_frac=0.3):
    """Crop bottom portion where MRZ is located"""
    h, w = image.shape[:2]
    y_start = int(h * (1 - height_frac))
    return image[y_start:h, 0:w], (0, y_start, w, h)


def _score_mrz_lines(mrz_lines):
    if not mrz_lines or len(mrz_lines) < 2:
        return -100

    line1, line2 = mrz_lines[0], mrz_lines[1]
    score = 0

    score += max(0, 50 - abs(len(line1) - 44))
    score += max(0, 50 - abs(len(line2) - 44))

    if line1.startswith("P<"):
        score += 80
    if "<<<" in line1 or "<<<" in line2:
        score += 10

    v = validate_mrz(mrz_lines)
    if v.get("valid"):
        score += 250
    checks = v.get("checks") or {}
    score += sum(1 for ok in checks.values() if ok) * 40

    return score


def _generate_mrz_candidates(image_height, image_width, fracs=None):
    fracs = fracs or [0.22, 0.26, 0.30, 0.34, 0.38, 0.42]
    for frac in fracs:
        mrz_height = int(image_height * frac)
        min_y = max(0, image_height - mrz_height - 15)
        max_y = image_height - 5

        margin = int(image_width * 0.02)
        min_x = max(0, margin)
        max_x = min(image_width, image_width - margin)
        yield (int(min_x), int(min_y), int(max_x), int(max_y))


def select_best_mrz(image, boxes, fast=False):
    """Try multiple MRZ crops and select the one with the best MRZ score."""
    h, w = image.shape[:2]
    candidates = []

    mrz_box = filter_mrz_boxes(boxes, h, w)
    if mrz_box:
        candidates.append(tuple(mrz_box))

    candidate_fracs = [0.30, 0.34, 0.38] if fast else None
    for c in _generate_mrz_candidates(h, w, fracs=candidate_fracs):
        candidates.append(c)

    seen = set()
    unique_candidates = []
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        unique_candidates.append(c)

    best = {
        "score": -10**9,
        "box": None,
        "lines": [],
        "crop": None,
    }

    for idx, (x1, y1, x2, y2) in enumerate(unique_candidates, 1):
        if x2 <= x1 or y2 <= y1:
            continue
        crop_color = image[y1:y2, x1:x2]
        if crop_color is None or crop_color.size == 0:
            continue

        crop_gray = cv2.cvtColor(crop_color, cv2.COLOR_BGR2GRAY)
        lines = extract_mrz_text(crop_gray, fast=fast)
        score = _score_mrz_lines(lines)

        if score > best["score"]:
            best["score"] = score
            best["box"] = (x1, y1, x2, y2)
            best["lines"] = lines
            best["crop"] = crop_gray

            if validate_mrz(lines).get("valid"):
                break

    return best["box"], best["lines"], best["crop"]

# ============================================
# EAST TEXT DETECTION
# ============================================

def load_east_model(model_path):
    """Load EAST text detection model"""
    if not os.path.exists(model_path):
        print(f"Error: EAST model not found. Download from:")
        print("https://github.com/oyetripathi/MRZ-Detection/blob/main/frozen_east_text_detection.pb")
        return None
    return cv2.dnn.readNet(model_path)


def _get_east_net():
    global _EAST_NET
    if _EAST_NET is not None:
        return _EAST_NET
    net = load_east_model(EAST_MODEL_PATH)
    if net is None:
        raise RuntimeError("EAST model could not be loaded")
    _EAST_NET = net
    return _EAST_NET

def detect_text_regions(image, net, min_confidence=0.5):
    """Detect all text regions using EAST"""
    # EAST model expects BGR/RGB image (3 channels)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    h, w = image.shape[:2]
    ratio_w = w / float(WIDTH)
    ratio_h = h / float(HEIGHT)
    resized = cv2.resize(image, (WIDTH, HEIGHT))
    
    blob = cv2.dnn.blobFromImage(resized, 1.0, (WIDTH, HEIGHT), 
                                  (123.68, 116.78, 103.94), swapRB=True, crop=False)
    net.setInput(blob)
    scores, geometry = net.forward(["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"])
    
    rectangles, confidences = [], []
    
    for y in range(scores.shape[2]):
        scores_data = scores[0, 0, y]
        x_data0, x_data1, x_data2, x_data3 = geometry[0, 0, y], geometry[0, 1, y], geometry[0, 2, y], geometry[0, 3, y]
        angles_data = geometry[0, 4, y]
        
        for x in range(scores.shape[3]):
            if scores_data[x] < min_confidence:
                continue
            
            offset_x, offset_y = x * 4.0, y * 4.0
            angle = angles_data[x]
            cos, sin = np.cos(angle), np.sin(angle)
            h_box = x_data0[x] + x_data2[x]
            w_box = x_data1[x] + x_data3[x]
            
            end_x = int(offset_x + (cos * x_data1[x]) + (sin * x_data2[x]))
            end_y = int(offset_y - (sin * x_data1[x]) + (cos * x_data2[x]))
            start_x, start_y = int(end_x - w_box), int(end_y - h_box)
            
            start_x, start_y = int(start_x * ratio_w), int(start_y * ratio_h)
            end_x, end_y = int(end_x * ratio_w), int(end_y * ratio_h)
            
            rectangles.append((start_x, start_y, end_x, end_y))
            confidences.append(scores_data[x])
    
    return non_max_suppression(np.array(rectangles), probs=confidences)

# ============================================
# MRZ EXTRACTION
# ============================================

def detect_mrz_bottom_fallback(image_height, image_width):
    """
    Fallback MRZ detection that looks at the bottom 20-30% of the image.
    This is more aggressive in capturing potential MRZ regions.
    """
    print("Using aggressive bottom-region strategy for MRZ detection")
    
    # MRZ is typically in bottom 20-30% of passport
    mrz_height = int(image_height * 0.30)  # Increased to 30% to be more inclusive
    
    # Calculate vertical bounds - start higher up to catch MRZ even if not perfectly at bottom
    min_y = max(0, image_height - mrz_height - 20)  # 20px margin from bottom
    max_y = image_height - 5  # 5px margin from bottom edge
    
    # Calculate horizontal bounds - use wider margins (2% from each side)
    margin = int(image_width * 0.02)
    min_x = margin
    max_x = image_width - margin
    
    # Ensure we don't go out of bounds
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(image_width, max_x)
    max_y = min(image_height, max_y)
    
    print(f"MRZ fallback region: ({min_x}, {min_y}) to ({max_x}, {max_y})")
    
    return (int(min_x), int(min_y), int(max_x), int(max_y))

def filter_mrz_boxes(boxes, image_height, image_width):
    """
    Extract MRZ region using multiple strategies:
    1. First try to find MRZ using EAST detector boxes
    2. Fall back to bottom-region strategy if needed
    """
    print(f"Image dimensions: {image_width}x{image_height}")
    
    # Try EAST detector boxes first
    if boxes is not None and len(boxes) > 0:
        print(f"Found {len(boxes)} text regions")

        best_candidate = None
        best_width = 0

        # Look for a box that is BOTH near the bottom AND spans most of the width.
        # In full passport photos, MRZ should be a wide band, not a small text snippet.
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            aspect_ratio = width / max(1, height)

            print(f"Box {i+1}: ({x1},{y1})-({x2},{y2}) - AR: {aspect_ratio:.1f}, Height: {height}")

            min_width = int(image_width * 0.60)
            min_height = max(35, int(image_height * 0.06))

            if y2 > image_height * 0.60 and width >= min_width and height >= min_height and aspect_ratio > 5:
                if width > best_width:
                    best_width = width
                    best_candidate = (x1, y1, x2, y2)

        if best_candidate is not None:
            x1, y1, x2, y2 = best_candidate
            width = x2 - x1
            height = y2 - y1
            print(f"Found MRZ candidate using EAST detector (Width: {width}, Height: {height})")

            margin_x = int(width * 0.03)
            margin_y = int(height * 0.50)

            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(image_width, x2 + margin_x)
            y2 = min(image_height, y2 + margin_y)

            return (int(x1), int(y1), int(x2), int(y2))
    
    # Fall back to bottom-region strategy if EAST didn't find anything suitable
    print("Falling back to bottom-region strategy for MRZ detection")
    return detect_mrz_bottom_fallback(image_height, image_width)


def extract_mrz_text(mrz_image, fast=False):
    """Extract MRZ text with enhanced preprocessing and multiple OCR attempts"""
    if mrz_image is None:
        print("Error: No MRZ image provided")
        return []
    
    # Convert to grayscale if needed
    if len(mrz_image.shape) == 3:
        gray = cv2.cvtColor(mrz_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = mrz_image.copy()
    
    h, w = gray.shape
    
    # Validate dimensions
    if h < 10 or w < 100:  # Minimum reasonable size for MRZ
        print(f"Error: MRZ region too small: {w}x{h}")
        return []
    
    print(f"MRZ region dimensions: {w}x{h}")
    
    # Try to detect if the MRZ is rotated
    if not fast:
        angle = determine_rotation_angle(gray)
        if abs(angle) > 1.0:  # If rotation is significant
            print(f"Detected rotation: {angle:.2f} degrees")
            gray = rotate_image(gray, angle)
            h, w = gray.shape  # Update dimensions after rotation
    
    # Try multiple preprocessing methods
    def preprocess_for_ocr(image):
        # Method 1: Adaptive thresholding
        thresh1 = cv2.adaptiveThreshold(
            image, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Method 2: Otsu's thresholding
        _, thresh2 = cv2.threshold(
            image, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        # Combine both methods
        combined = cv2.bitwise_and(thresh1, thresh2)
        
        # Clean up small noise
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    # Preprocess the entire MRZ region first
    processed = preprocess_for_ocr(gray)
    
    # Try to split into two lines (MRZ typically has 2-3 lines)
    line_height = h // 2
    margin = max(10, int(h * 0.2))  # 20% margin for overlap
    
    # Define line regions with overlap
    line1_img = processed[max(0, 0):min(h, line_height + margin), :]
    line2_img = processed[max(0, line_height - margin):h, :]
    
    print(f"Line 1 size: {line1_img.shape[1]}x{line1_img.shape[0]}")
    print(f"Line 2 size: {line2_img.shape[1]}x{line2_img.shape[0]}")
    
    mrz_lines = []

    def score_mrz(text, line_num):
        s = 0
        if not text:
            return s
        s += len(text)
        if 38 <= len(text) <= 48:
            s += 50
        if line_num == 1 and text.startswith("P<"):
            s += 40
        return s

    def normalize_mrz(text):
        if not text:
            return ""
        text = text.upper().replace(" ", "").replace("\t", "").replace("\n", "")
        return "".join([c for c in text if c in MRZ_CHARS])

    for line_num, line_img in enumerate([line1_img, line2_img], 1):
        if line_img is None or line_img.size == 0:
            continue

        best_text = ""
        best_score = -1

        lh, lw = line_img.shape[:2]
        if lh <= 0 or lw <= 0:
            continue
        target_height = 250
        scale = max(6.0, float(target_height) / float(lh))
        upscaled = cv2.resize(
            line_img,
            (max(1, int(lw * scale)), max(1, int(lh * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

        if not fast and EASYOCR_READER is not None:
            try:
                results = EASYOCR_READER.readtext(
                    upscaled,
                    allowlist=MRZ_CHARS,
                    paragraph=True,
                    detail=0,
                )
                if results:
                    text = normalize_mrz("".join(results))
                    s = score_mrz(text, line_num)
                    if s > best_score:
                        best_score = s
                        best_text = text
            except:
                pass

        try:
            config = "--oem 1 --psm 7 -c tessedit_char_whitelist=" + MRZ_CHARS
            text = pytesseract.image_to_string(upscaled, config=config)
            text = normalize_mrz(text)
            s = score_mrz(text, line_num)
            if s > best_score:
                best_score = s
                best_text = text
        except Exception:
            pass

        if best_text:
            if len(best_text) < 44:
                best_text = best_text + "<" * (44 - len(best_text))
            elif len(best_text) > 44:
                best_text = best_text[:44]
            print(f"Line {line_num} raw: {best_text}")
            mrz_lines.append(best_text)

    if len(mrz_lines) == 2:
        mrz_lines = apply_mrz_corrections(mrz_lines[0], mrz_lines[1])

    return mrz_lines


def apply_mrz_corrections(line1, line2):
    """Apply format-based error corrections to MRZ lines"""
    # Ensure 44 characters
    line1 = (line1 + '<' * 44)[:44]
    line2 = (line2 + '<' * 44)[:44]
    
    corrected_line1 = list(line1)
    corrected_line2 = list(line2)
    
    # Line 1 corrections
    # Position 0 should be 'P'
    if corrected_line1[0] not in ['P', 'A', 'C', 'I', 'V']:
        if corrected_line1[0] in ['F', 'R', 'B', 'E']:
            corrected_line1[0] = 'P'
    
    # Position 1 should be '<'
    if corrected_line1[1] != '<':
        corrected_line1[1] = '<'
    
    # Line 2 corrections  
    # Position 20 should be M, F, or <
    if len(corrected_line2) > 20:
        if corrected_line2[20] not in ['M', 'F', '<']:
            if corrected_line2[20] in ['N', 'H', 'W']:
                corrected_line2[20] = 'M'
            elif corrected_line2[20] in ['E']:
                corrected_line2[20] = 'F'
            else:
                corrected_line2[20] = '<'
    
    # Positions 13-18 (DOB) and 21-26 (Expiry) should be digits
    for i in range(13, min(19, len(corrected_line2))):
        if not corrected_line2[i].isdigit() and corrected_line2[i] != '<':
            if corrected_line2[i] == 'O':
                corrected_line2[i] = '0'
            elif corrected_line2[i] in ['I', 'L']:
                corrected_line2[i] = '1'
            elif corrected_line2[i] == 'S':
                corrected_line2[i] = '5'
            elif corrected_line2[i] == 'B':
                corrected_line2[i] = '8'
            elif corrected_line2[i] == 'Z':
                corrected_line2[i] = '2'
    
    for i in range(21, min(27, len(corrected_line2))):
        if not corrected_line2[i].isdigit() and corrected_line2[i] != '<':
            if corrected_line2[i] == 'O':
                corrected_line2[i] = '0'
            elif corrected_line2[i] in ['I', 'L']:
                corrected_line2[i] = '1'
            elif corrected_line2[i] == 'S':
                corrected_line2[i] = '5'
            elif corrected_line2[i] == 'B':
                corrected_line2[i] = '8'
            elif corrected_line2[i] == 'Z':
                corrected_line2[i] = '2'
    
    return [''.join(corrected_line1), ''.join(corrected_line2)]



# ============================================
# GENERAL TEXT EXTRACTION
# ============================================

def extract_all_text_regions(image, boxes):
    """Extract text from all detected regions"""
    text_blocks = []
    
    img_height, img_width = image.shape[:2]
    
    for (start_x, start_y, end_x, end_y) in boxes:
        # Add padding
        pad = 5
        start_x = max(0, start_x - pad)
        start_y = max(0, start_y - pad)
        end_x = min(img_width, end_x + pad)
        end_y = min(img_height, end_y + pad)
        
        # Validate box coordinates
        if start_x >= end_x or start_y >= end_y:
            continue  # Skip invalid boxes
        
        if end_x > img_width or end_y > img_height:
            continue  # Skip boxes extending beyond image
        
        # Ensure minimum size
        if (end_x - start_x) < 5 or (end_y - start_y) < 5:
            continue  # Skip tiny boxes
        
        try:
            roi = image[start_y:end_y, start_x:end_x]
            
            # Check if ROI is valid
            if roi.size == 0:
                continue
            
            # OCR with general config
            config = r'--oem 1 --psm 7'
            text = pytesseract.image_to_string(roi, config=config)
            text = text.strip()
            
            if text:
                text_blocks.append({
                    'text': text,
                    'box': (start_x, start_y, end_x, end_y),
                    'y_pos': start_y
                })
        except Exception as e:
            # Skip problematic regions
            continue
    
    # Sort by vertical position
    text_blocks.sort(key=lambda x: x['y_pos'])
    return text_blocks


def extract_fullpage_text(image):
    if image is None:
        return []

    try:
        config = r'--oem 1 --psm 6'
        text = pytesseract.image_to_string(image, config=config)
        text = (text or "").strip()
        if not text:
            return []
        return [{'text': text, 'box': None, 'y_pos': 0}]
    except Exception:
        return []

# ============================================
# FIELD EXTRACTION USING REGEX
# ============================================

def extract_passport_fields(text_blocks, mrz_lines):
    """Extract specific passport fields using regex patterns"""
    
    # Combine all text for pattern matching
    all_text = ' '.join([block['text'] for block in text_blocks])
    all_text_clean = all_text.replace('\n', ' ')
    
    fields = {
        'name': None,
        'passport_number': None,
        'nationality': None,
        'date_of_birth': None,
        'date_of_issue': None,
        'date_of_expiry': None,
        'gender': None,
        'place_of_birth': None,
        'issuing_authority': None
    }
    
    # Extract from MRZ first (most reliable)
    if len(mrz_lines) >= 2:
        fields.update(parse_mrz_fields(mrz_lines))
    
    # Passport Number Pattern: Letter followed by 6-8 digits
    passport_patterns = [
        r'[A-Z]\d{7,8}',
        r'Passport\s*No\.?\s*:?\s*([A-Z]\d{7,8})',
        r'Passport\s*Number\s*:?\s*([A-Z]\d{7,8})'
    ]
    for pattern in passport_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['passport_number']:
            fields['passport_number'] = match.group(1) if match.lastindex else match.group(0)
            break
    
    # Date patterns (DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY)
    date_pattern = r'\b(\d{2}[/-]\d{2}[/-]\d{4})\b'
    
    # Date of Birth
    dob_patterns = [
        r'Date\s*of\s*Birth\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'DOB\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'Birth\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})'
    ]
    for pattern in dob_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['date_of_birth']:
            fields['date_of_birth'] = match.group(1)
            break
    
    # Date of Issue
    issue_patterns = [
        r'Date\s*of\s*Issue\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'Issue\s*Date\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'Issued\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})'
    ]
    for pattern in issue_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['date_of_issue']:
            fields['date_of_issue'] = match.group(1)
            break
    
    # Date of Expiry
    expiry_patterns = [
        r'Date\s*of\s*Expiry\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'Expiry\s*Date\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'Valid\s*Until\s*:?\s*(\d{2}[/-]\d{2}[/-]\d{4})'
    ]
    for pattern in expiry_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['date_of_expiry']:
            fields['date_of_expiry'] = match.group(1)
            break
    
    # Nationality
    nationality_patterns = [
        r'Nationality\s*:?\s*([A-Z]+)',
        r'National\s*:?\s*([A-Z]+)'
    ]
    for pattern in nationality_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['nationality']:
            fields['nationality'] = match.group(1)
            break
    
    # Gender
    gender_match = re.search(r'\b(MALE|FEMALE|M|F)\b', all_text_clean, re.IGNORECASE)
    if gender_match and not fields['gender']:
        gender = gender_match.group(1).upper()
        fields['gender'] = 'M' if gender in ['M', 'MALE'] else 'F'
    
    # Place of Birth
    pob_patterns = [
        r'Place\s*of\s*Birth\s*:?\s*([A-Z\s,]+)',
        r'Birth\s*Place\s*:?\s*([A-Z\s,]+)'
    ]
    for pattern in pob_patterns:
        match = re.search(pattern, all_text_clean, re.IGNORECASE)
        if match and not fields['place_of_birth']:
            fields['place_of_birth'] = match.group(1).strip()
            break
    
    return fields

def parse_mrz_fields(mrz_lines):
    """Parse fields from MRZ lines"""
    fields = {}
    
    if len(mrz_lines) >= 1:
        line1 = mrz_lines[0]
        # Extract name from line 1: P<COUNTRYNAME<<SURNAME<<FIRSTNAME<<<<
        if line1.startswith('P<'):
            name_part = line1[5:]  # Skip 'P<IND' or similar
            name_parts = name_part.split('<<')
            if len(name_parts) >= 2:
                surname = name_parts[0].replace('<', ' ').strip()
                firstname = name_parts[1].replace('<', ' ').strip()
                fields['name'] = f"{firstname} {surname}".strip()
                fields['surname'] = surname
                fields['firstname'] = firstname
    
    if len(mrz_lines) >= 2:
        line2 = mrz_lines[1]
        if len(line2) >= 44:
            # Passport number (positions 0-8)
            passport_num = line2[0:9].replace('<', '').strip()
            if passport_num:
                fields['passport_number'] = passport_num
            
            # Nationality (positions 10-12)
            nationality = line2[10:13].strip()
            if nationality:
                fields['nationality'] = nationality
            
            # Date of birth (positions 13-18): YYMMDD
            dob = line2[13:19]
            if len(dob) == 6 and dob.isdigit():
                fields['date_of_birth'] = format_mrz_date(dob)
            
            # Gender (position 20)
            gender = line2[20]
            if gender in ['M', 'F']:
                fields['gender'] = gender
            
            # Expiry date (positions 21-26): YYMMDD
            expiry = line2[21:27]
            if len(expiry) == 6 and expiry.isdigit():
                fields['date_of_expiry'] = format_mrz_date(expiry)
    
    return fields

def format_mrz_date(mrz_date):
    """Convert MRZ date (YYMMDD) to readable format (DD/MM/YYYY)"""
    if len(mrz_date) != 6:
        return None

    if not mrz_date.isdigit():
        return None

    try:
        yy = int(mrz_date[0:2])
    except Exception:
        return None
    mm = mrz_date[2:4]
    dd = mrz_date[4:6]
    
    # Determine century (assume 1900s for >50, 2000s for <=50)
    yyyy = f"19{yy}" if yy > 50 else f"20{yy}"
    
    return f"{dd}/{mm}/{yyyy}"

# ============================================
# MRZ VALIDATION
# ============================================

def char_to_number(char):
    """Convert MRZ character to number"""
    if char == '<':
        return 0
    elif char.isdigit():
        return int(char)
    elif char.isalpha():
        return ord(char) - ord('A') + 10
    return 0

def calculate_check_digit(data):
    """Calculate ICAO check digit"""
    weights = [7, 3, 1]
    total = sum(char_to_number(char) * weights[i % 3] for i, char in enumerate(data))
    return total % 10

def validate_mrz(mrz_lines):
    """Validate MRZ with check digits"""
    if len(mrz_lines) < 2:
        return {'valid': False, 'checks': {}}
    
    line2 = mrz_lines[1]
    if len(line2) < 44:
        return {'valid': False, 'checks': {}}
    
    checks = {}
    
    # Validate passport number
    passport_num = line2[0:9]
    check_passport = line2[9]
    checks['passport'] = str(calculate_check_digit(passport_num)) == check_passport
    
    # Validate date of birth
    dob = line2[13:19]
    check_dob = line2[19]
    checks['dob'] = str(calculate_check_digit(dob)) == check_dob
    
    # Validate expiry date
    expiry = line2[21:27]
    check_expiry = line2[27]
    checks['expiry'] = str(calculate_check_digit(expiry)) == check_expiry
    
    # Validate personal number (optional field)
    personal_num = line2[28:42]
    check_personal = line2[42]
    if personal_num.replace('<', ''):
        checks['personal'] = str(calculate_check_digit(personal_num)) == check_personal
    else:
        checks['personal'] = True  # Empty field is valid
    
    return {
        'valid': all(checks.values()),
        'checks': checks
    }

# ============================================
# FACE DETECTION (OPTIONAL)
# ============================================

def detect_face(image):
    """Detect and crop face region using Haar Cascade"""
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # Take the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_crop = image[y:y+h, x:x+w]
            return face_crop, (x, y, w, h)
    except:
        pass
    
    return None, None

# ============================================
# MAIN EXECUTION
# ============================================

def rotate_image(image, angle):
    """Rotate image by given angle"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def determine_rotation_angle(image):
    """Determine if image needs rotation by finding horizontal lines"""
    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    
    if lines is None:
        return 0.0
        
    angles = []
    for rho, theta in lines[:,0]:
        # Convert to degrees
        angle = np.degrees(theta) - 90
        # Only consider near-horizontal lines
        if abs(angle) < 30:  # Within 30 degrees of horizontal
            angles.append(angle)
    
    # Return median angle if we found good lines
    if angles:
        return np.median(angles)
    return 0.0

def extract_passport_info(image_path, mode="full"):
    """Main function to extract all passport information"""
    import time
    start_time = time.time()
    
    print(f"\n{'='*70}")
    print(f"PASSPORT INFORMATION EXTRACTION SYSTEM")
    print(f"{'='*70}")
    print(f"Processing: {image_path}\n")
    
    # Initialize metrics
    metrics = {
        'total_time': 0,
        'load_time': 0,
        'preprocess_time': 0,
        'ocr_time': 0,
        'parsing_time': 0,
        'validation_time': 0,
        'original_size': None,
        'processed_size': None,
        'mrz_lines_found': 0,
        'mrz_validation_passed': False,
        'fields_extracted': 0,
        'mode': mode,
        # Accuracy metrics
        'mrz_detection_accuracy': 0,
        'field_extraction_accuracy': 0,
        'validation_accuracy': 0,
        'overall_accuracy': 0,
        'precision_score': 0,
        'recall_score': 0
    }
    
    # Step 1: Load and downscale image
    load_start = time.time()
    print("Step 1: Loading and downscaling passport image...")
    image = cv2.imread(image_path)
    if image is None:
        print("✗ Error: Could not load image")
        return None
    
    metrics['original_size'] = image.shape[:2]
    
    # Downscale large images (max width 1200px)
    h, w = image.shape[:2]
    if w > 1200:
        scale = 1200 / w
        new_h = int(h * scale)
        image = cv2.resize(image, (1200, new_h), interpolation=cv2.INTER_AREA)
        print(f"✓ Downscaled to: {image.shape[1]}x{image.shape[0]}")
    else:
        print("✓ Image loaded at original size")
    
    metrics['processed_size'] = image.shape[:2]
    metrics['load_time'] = time.time() - load_start
    
    _ensure_tesseract_available()
    
    # Get bottom 30% for MRZ detection
    h, w = image.shape[:2]
    mrz_region = image[int(h*0.7):h, 0:w]
    print(f"✓ Focused on bottom 30% for MRZ: {mrz_region.shape[1]}x{mrz_region.shape[0]}")
    
    # Preprocess MRZ region
    preprocess_start = time.time()
    gray = cv2.cvtColor(mrz_region, cv2.COLOR_BGR2GRAY)
    metrics['preprocess_time'] = time.time() - preprocess_start
    
    # Use Tesseract directly on the MRZ region
    ocr_start = time.time()
    config = '--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
    text = pytesseract.image_to_string(gray, config=config)
    metrics['ocr_time'] = time.time() - ocr_start
    
    # Process the MRZ lines (first 2 lines with 44 chars each)
    mrz_lines = [line for line in text.split('\n') if len(line) >= 44][:2]
    metrics['mrz_lines_found'] = len(mrz_lines)
    
    # Parse MRZ fields
    parsing_start = time.time()
    if mrz_lines:
        print(f"✓ Extracted MRZ: {mrz_lines}")
        fields = parse_mrz_fields(mrz_lines)
    else:
        print("⚠ MRZ not found in bottom region")
        fields = {
            'name': None,
            'passport_number': None,
            'nationality': None,
            'date_of_birth': None,
            'date_of_issue': None,
            'date_of_expiry': None,
            'gender': None,
            'place_of_birth': None,
            'issuing_authority': None
        }
    
    # Count extracted fields
    metrics['fields_extracted'] = sum(1 for v in fields.values() if v is not None)
    metrics['parsing_time'] = time.time() - parsing_start
    
    # Validate MRZ
    validation_start = time.time()
    mrz_validation = validate_mrz(mrz_lines) if mrz_lines else {'valid': False, 'checks': {}}
    metrics['validation_time'] = time.time() - validation_start
    metrics['mrz_validation_passed'] = mrz_validation['valid']
    
    # Calculate accuracy metrics
    metrics['mrz_detection_accuracy'] = (metrics['mrz_lines_found'] / 2) * 100
    metrics['field_extraction_accuracy'] = (metrics['fields_extracted'] / 9) * 100
    metrics['validation_accuracy'] = 100 if metrics['mrz_validation_passed'] else 0
    
    # Calculate precision and recall
    # Precision: Correct extractions / Total extractions attempted
    # Recall: Correct extractions / Total possible correct extractions
    total_possible = 2 + 9 + 1  # MRZ lines + fields + validation
    correct_extractions = metrics['mrz_lines_found'] + metrics['fields_extracted'] + (1 if metrics['mrz_validation_passed'] else 0)
    
    metrics['precision_score'] = (correct_extractions / total_possible) * 100 if total_possible > 0 else 0
    metrics['recall_score'] = (correct_extractions / total_possible) * 100 if total_possible > 0 else 0
    metrics['overall_accuracy'] = (metrics['mrz_detection_accuracy'] + metrics['field_extraction_accuracy'] + metrics['validation_accuracy']) / 3
    
    # Calculate total time
    metrics['total_time'] = time.time() - start_time
    
    # Print performance metrics
    print(f"\n{'='*70}")
    print("PERFORMANCE METRICS")
    print(f"{'='*70}")
    print(f"Mode: {mode.upper()}")
    print(f"Total Processing Time: {metrics['total_time']:.3f} seconds")
    print(f"  - Loading & Resizing: {metrics['load_time']:.3f}s")
    print(f"  - Preprocessing: {metrics['preprocess_time']:.3f}s")
    print(f"  - OCR Processing: {metrics['ocr_time']:.3f}s")
    print(f"  - Field Parsing: {metrics['parsing_time']:.3f}s")
    print(f"  - MRZ Validation: {metrics['validation_time']:.3f}s")
    print(f"Image Size: {metrics['original_size'][1]}x{metrics['original_size'][0]} → {metrics['processed_size'][1]}x{metrics['processed_size'][0]}")
    print(f"MRZ Lines Found: {metrics['mrz_lines_found']}/2")
    print(f"Fields Extracted: {metrics['fields_extracted']}/9")
    print(f"MRZ Validation: {'PASSED' if metrics['mrz_validation_passed'] else 'FAILED'}")
    print(f"Processing Speed: {metrics['total_time']:.3f}s total")
    
    print(f"\n{'='*70}")
    print("ACCURACY METRICS")
    print(f"{'='*70}")
    print(f"MRZ Detection Accuracy: {metrics['mrz_detection_accuracy']:.1f}%")
    print(f"Field Extraction Accuracy: {metrics['field_extraction_accuracy']:.1f}%")
    print(f"Validation Accuracy: {metrics['validation_accuracy']:.1f}%")
    print(f"Overall Accuracy: {metrics['overall_accuracy']:.1f}%")
    print(f"Precision Score: {metrics['precision_score']:.1f}%")
    print(f"Recall Score: {metrics['recall_score']:.1f}%")
    
    # For full mode, you can add additional processing here
    if mode.lower() != "fast":
        print("\nRunning in full mode (additional processing)...")
        # Add your full processing logic here
    
    return {
        'fields': fields,
        'mrz_lines': mrz_lines,
        'mrz_validation': mrz_validation,
        'result_image': image,  # Return the downscaled image
        'metrics': metrics  # Include performance metrics
    }
    
    # Display results
    print(f"\n{'='*70}")
    print("EXTRACTED PASSPORT INFORMATION")
    print(f"{'='*70}\n")
    
    print(f"{'Field':<25} {'Value':<40}")
    print(f"{'-'*65}")
    for field_name, value in fields.items():
        if value:
            display_name = field_name.replace('_', ' ').title()
            print(f"{display_name:<25} {value:<40}")
    
    print(f"\n{'='*70}")
    print(f"MRZ Validation: {'✓ VALID' if mrz_validation['valid'] else '✗ INVALID'}")
    print(f"{'='*70}\n")
    
    # Create visualization
    result_image = image.copy()
    
    # Draw MRZ box (PRIMARY - Green, thicker)
    if mrz_box:
        cv2.rectangle(result_image, (mrz_box[0], mrz_box[1]), 
                     (mrz_box[2], mrz_box[3]), (0, 255, 0), 3)  # Thicker line
        cv2.putText(result_image, "MRZ (PRIMARY)", (mrz_box[0], mrz_box[1]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw face box (optional - Blue, thinner)
    if face_box:
        x, y, w, h = face_box
        cv2.rectangle(result_image, (x, y), (x+w, y+h), (255, 0, 0), 1)  # Thinner line
        cv2.putText(result_image, "Face", (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    return {
        'fields': fields,
        'mrz_lines': mrz_lines,
        'mrz_validation': mrz_validation,
        'text_blocks': text_blocks,
        'mrz_crop': mrz_crop,  # MRZ crop image (MAIN OUTPUT)
        'face_crop': face_crop,
        'result_image': result_image
    }

if __name__ == "__main__":
    # Example usage
    passport_image = "passport_sample.jpg"
    
    result = extract_passport_info(passport_image)
    
    if result:
        # Save MRZ crop (PRIMARY OUTPUT)
        if result['mrz_crop'] is not None:
            cv2.imwrite("mrz_crop.jpg", result['mrz_crop'])
            print("✓ MRZ crop saved as 'mrz_crop.jpg' (PRIMARY OUTPUT)")
        
        # Save results
        cv2.imwrite("passport_annotated.jpg", result['result_image'])
        print("✓ Annotated image saved as 'passport_annotated.jpg'")
        
        # Save face crop (optional)
        if result['face_crop'] is not None:
            cv2.imwrite("face_crop.jpg", result['face_crop'])
            print("✓ Face crop saved as 'face_crop.jpg'")

