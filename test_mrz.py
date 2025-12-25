import cv2
import numpy as np
import pytesseract
from passport_extraction import extract_passport_info
import sys
from pathlib import Path

def main():
    # Try with the sample image
    # Usage: python test_mrz.py <image_path>
    folder = Path(__file__).resolve().parent
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    if image_path is None:
        candidates = [
            "passport_sample.jpg",
            "uk_passport.jpg",
            "sample.jpeg",
            "test_passport_sample_mrz.jpg",
            "test_1_mrz.jpg",
            "test_passport_hashimi.jpg",
            "test_passport_farsi.jpg",
        ]
        for c in candidates:
            p = folder / c
            if p.exists():
                image_path = str(p)
                break
    else:
        p = Path(image_path)
        if not p.is_absolute():
            p = folder / p
        image_path = str(p)
    
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        print("Available images in folder:")
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for f in sorted(folder.glob(ext)):
                print(f"- {f.name}")
        return
    
    # Display image info
    print(f"Image loaded: {image.shape[1]}x{image.shape[0]}")
    
    # Extract MRZ info
    print("\nExtracting MRZ information...")
    result = extract_passport_info(image_path)
    
    if result and 'mrz_lines' in result and result['mrz_lines']:
        print("\nDetected MRZ lines:")
        for i, line in enumerate(result['mrz_lines'], 1):
            print(f"Line {i}: {line}")
    else:
        print("\nNo MRZ lines detected.")
        
        # If no MRZ found, try with just the bottom 30% of the image
        print("\nTrying with bottom 30% of the image...")
        h, w = image.shape[:2]
        bottom_30 = image[int(h*0.7):, :]
        cv2.imwrite("bottom_30.jpg", bottom_30)
        
        # Try again with just the bottom part
        result = extract_passport_info("bottom_30.jpg")
        if result and 'mrz_lines' in result and result['mrz_lines']:
            print("\nDetected MRZ lines in bottom 30%:")
            for i, line in enumerate(result['mrz_lines'], 1):
                print(f"Line {i}: {line}")
        else:
            print("\nStill no MRZ detected. Showing debug info:")
            # Show debug info from the extraction
            if result:
                for key, value in result.items():
                    if key not in ['result_image', 'mrz_crop', 'face_crop']:
                        print(f"{key}: {value}")

if __name__ == "__main__":
    main()
