import cv2
import numpy as np
import pytesseract
from imutils.object_detection import non_max_suppression
import os

# Configuration
EAST_MODEL_PATH = "frozen_east_text_detection.pb"
MIN_CONFIDENCE = 0.5
WIDTH = 320
HEIGHT = 320
MRZ_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"

def preprocess_image(image):
    """Apply preprocessing to enhance image quality"""
    h, w = image.shape[:2]
    if w > 1000:
        image = cv2.resize(image, (1000, int(h * 1000 / w)))
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    gray = cv2.filter2D(gray, -1, kernel)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    return gray, binary

def load_east_model(model_path):
    """Load EAST text detection model"""
    if not os.path.exists(model_path):
        print(f"Error: EAST model not found. Download from:")
        print("https://github.com/oyetripathi/MRZ-Detection/blob/main/frozen_east_text_detection.pb")
        return None
    return cv2.dnn.readNet(model_path)

def detect_text_east(image, net, min_confidence=0.5):
    """Detect text regions using EAST"""
    h, w = image.shape[:2]
    ratio_w = w / float(WIDTH)
    ratio_h = h / float(HEIGHT)
    resized = cv2.resize(image, (WIDTH, HEIGHT))
    
    blob = cv2.dnn.blobFromImage(resized, 1.0, (WIDTH, HEIGHT), (123.68, 116.78, 103.94), swapRB=True, crop=False)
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

def filter_mrz_boxes(boxes, image_height):
    """Filter detected boxes to find MRZ region"""
    if len(boxes) == 0:
        return None
    
    bottom_threshold = image_height * 0.6
    bottom_boxes = []
    
    for (start_x, start_y, end_x, end_y) in boxes:
        if start_y > bottom_threshold:
            width, height = end_x - start_x, end_y - start_y
            if height > 0 and (width / height) > 5:
                bottom_boxes.append((start_x, start_y, end_x, end_y))
    
    if not bottom_boxes:
        return None
    
    bottom_boxes.sort(key=lambda b: b[1])
    mrz_boxes = bottom_boxes[-3:] if len(bottom_boxes) >= 3 else bottom_boxes
    
    min_x = max(0, min([box[0] for box in mrz_boxes]) - 10)
    min_y = max(0, min([box[1] for box in mrz_boxes]) - 10)
    max_x = max([box[2] for box in mrz_boxes]) + 10
    max_y = max([box[3] for box in mrz_boxes]) + 10
    
    return (min_x, min_y, max_x, max_y)

def extract_text_tesseract(mrz_image):
    """Extract text using Tesseract OCR"""
    if mrz_image is None:
        return []
    
    config = r'--oem 1 --psm 6 -c tessedit_char_whitelist=' + MRZ_CHARS
    text = pytesseract.image_to_string(mrz_image, config=config)
    
    lines = []
    for line in text.split('\n'):
        cleaned = line.replace(' ', '').upper()
        if len(cleaned) > 20:
            lines.append(cleaned)
    return lines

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

def validate_mrz_line(line):
    """Validate MRZ line with check digits"""
    result = {'valid': False, 'checks': {}}
    
    if len(line) >= 44 and line[0] not in ['P', 'V', 'A', 'C', 'I']:
        passport_num, check_passport = line[0:9], line[9]
        dob, check_dob = line[13:19], line[19]
        expiry, check_expiry = line[21:27], line[27]
        personal_num, check_personal = line[28:42], line[42]
        
        result['checks']['passport'] = str(calculate_check_digit(passport_num)) == check_passport
        result['checks']['dob'] = str(calculate_check_digit(dob)) == check_dob
        result['checks']['expiry'] = str(calculate_check_digit(expiry)) == check_expiry
        result['checks']['personal'] = (not personal_num.replace('<', '')) or str(calculate_check_digit(personal_num)) == check_personal
        result['valid'] = all(result['checks'].values())
    
    return result

def validate_full_mrz(lines):
    """Validate all MRZ lines"""
    results = []
    overall_valid = True
    
    for i, line in enumerate(lines):
        validation = validate_mrz_line(line)
        results.append({'line_number': i + 1, 'line_text': line, 'validation': validation})
        if not validation['valid'] and validation['checks']:
            overall_valid = False
    
    return {'overall_valid': overall_valid, 'line_results': results}

def extract_mrz_from_passport(image_path):
    """Main function to extract and validate MRZ"""
    print(f"\n{'='*60}\nProcessing: {image_path}\n{'='*60}\n")
    
    print("Step 1: Loading image...")
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image")
        return None
    print("✓ Image loaded successfully")
    
    print("\nStep 2: Preprocessing image...")
    gray, binary = preprocess_image(image)
    print("✓ Preprocessing complete")
    
    print("\nStep 3: Loading EAST model...")
    net = load_east_model(EAST_MODEL_PATH)
    if net is None:
        return None
    print("✓ EAST model loaded")
    
    print("\nStep 4: Detecting text regions...")
    boxes = detect_text_east(gray, net, MIN_CONFIDENCE)
    print(f"✓ Detected {len(boxes)} text regions")
    
    print("\nStep 5: Locating MRZ region...")
    mrz_box = filter_mrz_boxes(boxes, image.shape[0])
    if mrz_box is None:
        print("✗ Could not locate MRZ region")
        return None
    print("✓ MRZ region located")
    
    print("\nStep 6: Cropping MRZ...")
    mrz_cropped = gray[mrz_box[1]:mrz_box[3], mrz_box[0]:mrz_box[2]]
    print("✓ MRZ cropped")
    
    print("\nStep 7: Extracting text with Tesseract OCR...")
    mrz_lines = extract_text_tesseract(mrz_cropped)
    print(f"✓ Extracted {len(mrz_lines)} lines")
    for i, line in enumerate(mrz_lines):
        print(f"  Line {i+1}: {line}")
    
    print("\nStep 8: Validating MRZ...")
    validation_results = validate_full_mrz(mrz_lines)
    
    print(f"\n{'='*60}\nVALIDATION RESULTS\n{'='*60}")
    for result in validation_results['line_results']:
        print(f"\nLine {result['line_number']}: {result['line_text']}")
        if result['validation']['checks']:
            for field, valid in result['validation']['checks'].items():
                print(f"  {field.capitalize()}: {'✓ PASS' if valid else '✗ FAIL'}")
    
    print(f"\n{'='*60}")
    print("OVERALL STATUS: " + ("✓ VALID MRZ" if validation_results['overall_valid'] else "✗ INVALID MRZ"))
    print(f"{'='*60}\n")
    
    result_image = image.copy()
    cv2.rectangle(result_image, (mrz_box[0], mrz_box[1]), (mrz_box[2], mrz_box[3]), (0, 255, 0), 2)
    
    return {'mrz_lines': mrz_lines, 'validation': validation_results, 'mrz_box': mrz_box, 'result_image': result_image}

if __name__ == "__main__":
    passport_image = "passport_sample.jpg"
    result = extract_mrz_from_passport(passport_image)
    
    if result:
        cv2.imwrite("mrz_detected.jpg", result['result_image'])
        print("Result image saved as 'mrz_detected.jpg'")
