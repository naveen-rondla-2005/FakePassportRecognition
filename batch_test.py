"""
Batch MRZ Extraction Testing Script
Tests MRZ extraction on all passport images in files/ directory
"""
import cv2
import os
import sys
from passport_extraction import extract_passport_info


def test_all_passports():
    """Test MRZ extraction on all images in files directory"""
    
    files_dir = "files"
    if not os.path.exists(files_dir):
        print(f"❌ Directory '{files_dir}' not found")
        return
    
    # Get all image files
    image_files = []
    for f in os.listdir(files_dir):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(f)
    
    image_files.sort()
    
    print("="*80)
    print(f"BATCH MRZ EXTRACTION TEST - {len(image_files)} Images")
    print("="*80)
    print()
    
    results = []
    
    for i, filename in enumerate(image_files, 1):
        filepath = os.path.join(files_dir, filename)
        
        print(f"\n[{i}/{len(image_files)}] Testing: {filename}")
        print("-" * 80)
        
        try:
            # Extract passport info
            result = extract_passport_info(filepath)
            
            if result and 'mrz_lines' in result:
                mrz_lines = result['mrz_lines']
                num_lines = len(mrz_lines)
                
                print(f"✅ Extracted {num_lines} MRZ line(s)")
                
                for j, line in enumerate(mrz_lines, 1):
                    print(f"   Line {j}: {line}")
                    
                # Save MRZ crop with numbered filename
                if 'mrz_crop' in result and result['mrz_crop'] is not None:
                    mrz_output = f"output_mrz_{i:02d}_{filename}"
                    cv2.imwrite(mrz_output, result['mrz_crop'])
                    print(f"   💾 Saved: {mrz_output}")
                
                # Record result
                results.append({
                    'File': filename,
                    'Lines': num_lines,
                    'Line 1': mrz_lines[0] if num_lines > 0 else 'N/A',
                    'Line 2': mrz_lines[1] if num_lines > 1 else 'N/A',
                    'Status': '✅' if num_lines == 2 else '⚠️'
                })
            else:
                print("❌ No MRZ extracted")
                results.append({
                    'File': filename,
                    'Lines': 0,
                    'Line 1': 'FAILED',
                    'Line 2': 'FAILED',
                    'Status': '❌'
                })
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            results.append({
                'File': filename,
                'Lines': 0,
                'Line 1': f'ERROR',
                'Line 2': f'ERROR',
                'Status': '❌'
            })
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    success_2_lines = sum(1 for r in results if r['Lines'] == 2)
    success_1_line = sum(1 for r in results if r['Lines'] == 1)
    failed = sum(1 for r in results if r['Lines'] == 0)
    
    print(f"\n✅ 2 Lines Extracted: {success_2_lines}/{len(results)}")
    print(f"⚠️  1 Line Extracted:  {success_1_line}/{len(results)}")
    print(f"❌ Failed:           {failed}/{len(results)}")
    
    success_rate = (success_2_lines / len(results) * 100) if results else 0
    print(f"\n📊 Success Rate: {success_rate:.1f}%")
    
    # Save results to file
    with open('batch_test_results.txt', 'w') as f:
        f.write("BATCH MRZ EXTRACTION RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for r in results:
            f.write(f"File: {r['File']}\n")
            f.write(f"Status: {r['Status']} ({r['Lines']} lines)\n")
            if r['Lines'] > 0:
                f.write(f"Line 1: {r['Line 1']}\n")
            if r['Lines'] > 1:
                f.write(f"Line 2: {r['Line 2']}\n")
            f.write("\n")
        
        f.write(f"\nSummary:\n")
        f.write(f"2 Lines: {success_2_lines}/{len(results)}\n")
        f.write(f"1 Line:  {success_1_line}/{len(results)}\n")
        f.write(f"Failed:  {failed}/{len(results)}\n")
        f.write(f"Success Rate: {success_rate:.1f}%\n")
    
    print("\n💾 Detailed results saved to: batch_test_results.txt")
    print("="*80)


if __name__ == "__main__":
    test_all_passports()
