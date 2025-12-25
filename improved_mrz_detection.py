"""
Improved MRZ Detection - Works with Full Passport Photos
Uses multiple detection strategies with fallbacks
"""
import cv2
import numpy as np


def detect_mrz_morphological(image):
    """
    Detect MRZ using morphological operations (horizontal line detection)
    MRZ has distinctive horizontal text pattern
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    h, w = gray.shape
    
    # Threshold
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Create horizontal kernel to detect text lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Look for MRZ candidates in bottom 30% of image
    bottom_region = int(h * 0.7)
    
    mrz_candidates = []
    for contour in contours:
        x, y, w_box, h_box = cv2.boundingRect(contour)
        
        # MRZ criteria:
        # - In bottom 30% of image
        # - Wide (> 60% of image width)
        # - Reasonable height (20-60 pixels)
        if (y > bottom_region and 
            w_box > w * 0.6 and 
            20 < h_box < 60):
            mrz_candidates.append((x, y, w_box, h_box))
    
    if mrz_candidates:
        # Sort by Y position (bottom-most first)
        mrz_candidates.sort(key=lambda box: box[1], reverse=True)
        
        # Take the two bottommost regions (2 MRZ lines)
        if len(mrz_candidates) >= 2:
            boxes = mrz_candidates[:2]
        else:
            boxes = [mrz_candidates[0]]
        
        # Combine into single MRZ region
        min_x = min(box[0] for box in boxes)
        min_y = min(box[1] for box in boxes)
        max_x = max(box[0] + box[2] for box in boxes)
        max_y = max(box[1] + box[3] for box in boxes)
        
        # Expand slightly
        min_x = max(0, min_x - 10)
        min_y = max(0, min_y - 20)
        max_x = min(w, max_x + 10)
        max_y = min(h, max_y + 20)
        
        return (min_x, min_y, max_x, max_y)
    
    return None


def detect_mrz_bottom_region(image):
    """
    Fallback: Extract bottom 12-15% of image as MRZ region
    """
    h, w = image.shape[:2]
    
    # MRZ is typically in bottom 12-15% of passport
    mrz_height = int(h * 0.15)
    min_y = h - mrz_height
    
    return (10, min_y, w - 10, h - 10)


def detect_mrz_region_robust(image_path):
    """
    Robust MRZ detection with multiple strategies
    Returns: (mrz_bbox, detection_method)
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Strategy 1: Try morphological detection
    mrz_box = detect_mrz_morphological(img)
    if mrz_box:
        print(f"✓ MRZ detected using morphological analysis")
        return mrz_box, "morphological"
    
    # Strategy 2: Try EAST detector (original method)
    # [This would integrate with existing EAST code]
    
    # Strategy 3: Fallback to bottom region
    mrz_box = detect_mrz_bottom_region(gray)
    print(f"✓ MRZ extracted from bottom region (fallback)")
    return mrz_box, "bottom_fallback"


def test_mrz_detection(image_path):
    """Test MRZ detection and visualize results"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not load {image_path}")
        return
    
    print(f"\nTesting: {image_path}")
    print("-" * 60)
    
    # Detect MRZ
    mrz_box, method = detect_mrz_region_robust(image_path)
    
    if mrz_box:
        min_x, min_y, max_x, max_y = mrz_box
        
        # Extract MRZ region
        mrz_crop = img[min_y:max_y, min_x:max_x]
        
        # Draw rectangle on original
        img_annotated = img.copy()
        cv2.rectangle(img_annotated, (min_x, min_y), (max_x, max_y), (0, 255, 0), 3)
        
        # Save results
        base_name = image_path.split('/')[-1].split('.')[0]
        cv2.imwrite(f"test_{base_name}_annotated.jpg", img_annotated)
        cv2.imwrite(f"test_{base_name}_mrz.jpg", mrz_crop)
        
        print(f"Method: {method}")
        print(f"MRZ Box: ({min_x}, {min_y}) to ({max_x}, {max_y})")
        print(f"MRZ Size: {max_x-min_x} x {max_y-min_y}")
        print(f"Saved: test_{base_name}_annotated.jpg, test_{base_name}_mrz.jpg")
    else:
        print("❌ Could not detect MRZ region")


if __name__ == "__main__":
    import sys
    
    # Test on sample images
    test_images = [
        "files/1.png",
        "files/6.jpg",
        "files/3.jpg",
        "passport_sample.jpg"
    ]
    
    for img_path in test_images:
        try:
            test_mrz_detection(img_path)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
