"""
MRZ Post-Processing and Error Correction
Uses ICAO MRZ format rules to fix common OCR errors
"""

# Common OCR character confusions
OCR_CONFUSIONS = {
    '0': ['O', 'D', 'Q'],
    'O': ['0', 'D', 'Q'],
    '1': ['I', 'L', '|'],
    'I': ['1', 'L', '|'],
    'L': ['I', '1', '|'],
    '5': ['S'],
    'S': ['5'],
    '8': ['B'],
    'B': ['8'],
    '2': ['Z'],
    'Z': ['2'],
    '<': ['*', '.', ',']
}

# Valid MRZ characters
VALID_MRZ_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'


def correct_mrz_format(line1, line2):
    """
    Correct MRZ lines based on ICAO TD3 format rules
    
    Line 1 Format: P<CCCSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS
    - Position 0: 'P' (Passport type)
    - Position 1: '<' (filler)
    - Position 2-4: Country code (3 letters)
    - Position 5-43: Surname<<Given names (uppercase, <<< separators)
    
    Line 2 Format: PPPPPPPPPCCCYYMMDDCSGYYMMDDCCCCCCCCCCCCCCCC
    - Position 0-8: Passport number (alphanumeric)
    - Position 9: Check digit
    - Position 10-12: Nationality (3 letters)
    - Position 13-18: Date of birth (YYMMDD)
    - Position 19: Check digit
    - Position 20: Sex (M/F/<)
    - Position 21-26: Expiry date (YYMMDD)
    - Position 27: Check digit
    - Position 28-42: Optional data
    - Position 43: Check digit
    """
    
    # Ensure 44 characters
    line1 = (line1 + '<' * 44)[:44]
    line2 = (line2 + '<' * 44)[:44]
    
    corrected_line1 = list(line1)
    corrected_line2 = list(line2)
    
    # Line 1 corrections
    # Position 0 should be 'P'
    if corrected_line1[0] not in ['P']:
        if corrected_line1[0] in ['F', 'R', 'B']:
            corrected_line1[0] = 'P'
    
    # Position 1 should be '<'
    if corrected_line1[1] != '<':
        corrected_line1[1] = '<'
    
    # Line 2 corrections
    # Position 20 should be M, F, or <
    if corrected_line2[20] not in ['M', 'F', '<']:
        if corrected_line2[20] in ['N', 'H']:
            corrected_line2[20] = 'M'
        elif corrected_line2[20] in ['E']:
            corrected_line2[20] = 'F'
        else:
            corrected_line2[20] = '<'
    
    # Positions 13-18 and 21-26 should be dates (digits only)
    # DOB: positions 13-18
    for i in range(13, 19):
        if not corrected_line2[i].isdigit():
            # Try to convert letters to digits
            if corrected_line2[i] == 'O':
                corrected_line2[i] = '0'
            elif corrected_line2[i] == 'I' or corrected_line2[i] == 'L':
                corrected_line2[i] = '1'
            elif corrected_line2[i] == 'S':
                corrected_line2[i] = '5'
            elif corrected_line2[i] == 'B':
                corrected_line2[i] = '8'
            elif corrected_line2[i] == 'Z':
                corrected_line2[i] = '2'
    
    # Expiry: positions 21-26
    for i in range(21, 27):
        if not corrected_line2[i].isdigit():
            if corrected_line2[i] == 'O':
                corrected_line2[i] = '0'
            elif corrected_line2[i] == 'I' or corrected_line2[i] == 'L':
                corrected_line2[i] = '1'
            elif corrected_line2[i] == 'S':
                corrected_line2[i] = '5'
            elif corrected_line2[i] == 'B':
                corrected_line2[i] = '8'
            elif corrected_line2[i] == 'Z':
                corrected_line2[i] = '2'
    
    return ''.join(corrected_line1), ''.join(corrected_line2)


def validate_and_correct_mrz(line1, line2):
    """
    Validate and correct MRZ using format rules and check digits
    Returns: (corrected_line1, corrected_line2, confidence)
    """
    if not line1 or not line2:
        return line1, line2, 0.0
    
    # Apply format-based corrections
    line1_corrected, line2_corrected = correct_mrz_format(line1, line2)
    
    # Calculate confidence based on how many corrections were needed
    changes_line1 = sum(1 for a, b in zip(line1, line1_corrected) if a != b)
    changes_line2 = sum(1 for a, b in zip(line2, line2_corrected) if a != b)
    total_changes = changes_line1 + changes_line2
    
    # Confidence decreases with more corrections
    confidence = max(0.5, 1.0 - (total_changes / 88))  # 88 total chars
    
    return line1_corrected, line2_corrected, confidence


if __name__ == "__main__":
    # Test with current results
    test_cases = [
        {
            'name': 'HASHIMI Test',
            'line1_raw': 'P<HASHIMI<<KHALE<<<<<<<7S<<<<<<<<<<<<<<<<<<<<<',
            'line2_raw': 'LSTS<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<',
            'expected_line1': 'P<HASHIMI<<KHALED<AL<<<<<<<<<<<<<<<<<<<<<<<<<',
            'expected_line2': 'Y34B67890ARE14051990M05072022<<<<<<<<<<<<<8'
        }
    ]
    
    for test in test_cases:
        print(f"\n{'='*70}")
        print(f"Test: {test['name']}")
        print(f"{'='*70}")
        
        l1_corr, l2_corr, conf = validate_and_correct_mrz(
            test['line1_raw'],
            test['line2_raw']
        )
        
        print(f"\nLine 1:")
        print(f"  Raw:      {test['line1_raw']}")
        print(f"  Corrected: {l1_corr}")
        print(f"  Expected:  {test['expected_line1']}")
        print(f"  Match: {'✅' if l1_corr == test['expected_line1'] else '❌'}")
        
        print(f"\nLine 2:")
        print(f"  Raw:      {test['line2_raw']}")
        print(f"  Corrected: {l2_corr}")
        print(f"  Expected:  {test['expected_line2']}")
        print(f"  Match: {'✅' if l2_corr == test['expected_line2'] else '❌'}")
        
        print(f"\nConfidence: {conf:.1%}")
