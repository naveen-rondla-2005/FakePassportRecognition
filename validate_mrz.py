"""
Perfect MRZ Extraction Validator
Tests extraction against known correct MRZ text
"""
import cv2
from passport_extraction import extract_passport_info

# Known correct MRZ for validation
VALIDATION_PASSPORTS = [
    {
        'file': 'test_passport_hashimi.jpg',
        'name': 'UAE Passport (HASHIMI, KHALED AL)',
        'expected_line1': 'P<HASHIMI<<KHALED<AL<<<<<<<<<<<<<<<<<<<<<<<',
        'expected_line2': 'Y34B67890ARE14051990M05072022<<<<<<<<<<<<<8'
    },
    {
        'file': 'test_passport_farsi.jpg',
        'name': 'UAE Passport (FARSI, AHMAD AL)',
        'expected_line1': 'P<FARSI<<AHMAD<AL<<<<<<<<<<<<<<<<<<<<<<<<<<',
        'expected_line2': 'Z43R34255ARE03071978M10022020<<<<<<<<<<<<<8'
    }
]


def compare_mrz_lines(expected, actual):
    """Compare two MRZ lines character by character"""
    if len(expected) != len(actual):
        return False, f"Length mismatch: expected {len(expected)}, got {len(actual)}"
    
    errors = []
    for i, (e, a) in enumerate(zip(expected, actual)):
        if e != a:
            errors.append(f"Pos {i}: expected '{e}', got '{a}'")
    
    if errors:
        return False, errors
    return True, "Perfect match!"


def validate_extraction(image_path, expected_line1, expected_line2, name):
    """Validate MRZ extraction against known correct text"""
    print(f"\n{'='*80}")
    print(f"Testing: {name}")
    print(f"{'='*80}")
    
    # Extract
    result = extract_passport_info(image_path)
    
    if not result or 'mrz_lines' not in result:
        print("❌ FAILED: No result returned")
        return False
    
    mrz_lines = result['mrz_lines']
    
    if len(mrz_lines) < 2:
        print(f"❌ FAILED: Only {len(mrz_lines)} line(s) extracted (need 2)")
        if len(mrz_lines) > 0:
            print(f"   Got: {mrz_lines[0]}")
        return False
    
    # Compare Line 1
    print(f"\nLine 1:")
    print(f"  Expected: {expected_line1}")
    print(f"  Got:      {mrz_lines[0]}")
    
    match1, details1 = compare_mrz_lines(expected_line1, mrz_lines[0])
    
    if match1:
        print("  ✅ PERFECT MATCH!")
    else:
        print(f"  ❌ ERRORS:")
        if isinstance(details1, list):
            for error in details1[:10]:  # Show first 10 errors
                print(f"     {error}")
            if len(details1) > 10:
                print(f"     ... and {len(details1) - 10} more errors")
        else:
            print(f"     {details1}")
    
    # Compare Line 2
    print(f"\nLine 2:")
    print(f"  Expected: {expected_line2}")
    print(f"  Got:      {mrz_lines[1]}")
    
    match2, details2 = compare_mrz_lines(expected_line2, mrz_lines[1])
    
    if match2:
        print("  ✅ PERFECT MATCH!")
    else:
        print(f"  ❌ ERRORS:")
        if isinstance(details2, list):
            for error in details2[:10]:
                print(f"     {error}")
            if len(details2) > 10:
                print(f"     ... and {len(details2) - 10} more errors")
        else:
            print(f"     {details2}")
    
    # Overall result
    if match1 and match2:
        print(f"\n🎉 SUCCESS: 100% ACCURATE EXTRACTION!")
        return True
    else:
        line1_accuracy = sum(1 for e, a in zip(expected_line1, mrz_lines[0]) if e == a) / len(expected_line1) * 100
        line2_accuracy = sum(1 for e, a in zip(expected_line2, mrz_lines[1]) if e == a) / len(expected_line2) * 100
        overall_accuracy = (line1_accuracy + line2_accuracy) / 2
        print(f"\n⚠️  PARTIAL: {overall_accuracy:.1f}% accuracy")
        print(f"   Line 1: {line1_accuracy:.1f}%")
        print(f"   Line 2: {line2_accuracy:.1f}%")
        return False


def run_validation():
    """Run validation on all test passports"""
    print("\n" + "="*80)
    print("MRZ EXTRACTION VALIDATION TEST")
    print("="*80)
    
    passed = 0
    total = len(VALIDATION_PASSPORTS)
    
    for passport in VALIDATION_PASSPORTS:
        success = validate_extraction(
            passport['file'],
            passport['expected_line1'],
            passport['expected_line2'],
            passport['name']
        )
        if success:
            passed += 1
    
    # Summary
    print(f"\n{'='*80}")
    print("VALIDATION SUMMARY")
    print(f"{'='*80}")
    print(f"\n✅ Passed: {passed}/{total}")
    print(f"❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print(f"\n🏆 PERFECT! All {total} passports extracted with 100% accuracy!")
    else:
        print(f"\n⚠️  Need more work - {total - passed} passport(s) still have errors")
    
    return passed == total


if __name__ == "__main__":
    run_validation()
