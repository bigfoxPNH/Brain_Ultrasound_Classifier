"""
Test AI preprocessing methods without GUI dependencies
"""

import cv2
import numpy as np
import os
import glob
import time
from pathlib import Path

def test_traditional_vs_ai():
    """Compare traditional and AI methods"""
    
    print("AI Preprocessing Test")
    print("====================")
    
    # Find sample image
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    image_files = []
    for ext in ['*.png', '*.PNG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        image_files.extend(files)
    
    if not image_files:
        print("No sample images found")
        return
    
    image_path = image_files[0]
    print(f"Testing with: {os.path.basename(image_path)}")
    
    # Load image
    original = cv2.imread(image_path)
    if original is None:
        print("Could not load image")
        return
    
    print(f"Original shape: {original.shape}")
    
    # Test 1: Traditional method
    print("\n1. Testing Traditional Preprocessing...")
    try:
        from image_preprocessing import ImagePreprocessor
        
        start_time = time.time()
        traditional_processor = ImagePreprocessor(final_size=224)
        processed_traditional, info_traditional = traditional_processor.preprocess_image(original)
        traditional_time = time.time() - start_time
        
        print(f"   ✓ Success - Time: {traditional_time:.2f}s")
        print(f"   ✓ Output shape: {processed_traditional.shape}")
        print(f"   ✓ Crop info: {info_traditional.get('crop_info', {}).get('bbox', 'N/A')}")
        
        # Save result
        output_dir = os.path.join(os.path.dirname(__file__), "test_results")
        os.makedirs(output_dir, exist_ok=True)
        
        filename = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(output_dir, f"{filename}_traditional.png"), processed_traditional)
        
    except Exception as e:
        print(f"   ✗ Traditional method failed: {e}")
        return
    
    # Test 2: AI U-Net method (simulated)
    print("\n2. Testing AI U-Net Method...")
    try:
        from ai_preprocessing import AIPreprocessor, PreprocessingMethod
        
        start_time = time.time()
        ai_processor = AIPreprocessor(
            method=PreprocessingMethod.UNET,
            target_size=(224, 224)
        )
        processed_ai, info_ai = ai_processor.preprocess_image(original)
        ai_time = time.time() - start_time
        
        print(f"   ✓ Success - Time: {ai_time:.2f}s")
        print(f"   ✓ Output shape: {processed_ai.shape}")
        print(f"   ✓ Method used: {info_ai.get('final_method', 'unknown')}")
        print(f"   ✓ Success: {info_ai.get('success', False)}")
        
        # Save result
        cv2.imwrite(os.path.join(output_dir, f"{filename}_ai_unet.png"), processed_ai)
        
    except Exception as e:
        print(f"   ✗ AI U-Net method failed: {e}")
    
    # Test 3: Advanced Preprocessor with fallback
    print("\n3. Testing Advanced Preprocessor...")
    try:
        from advanced_preprocessing import AdvancedPreprocessor, PreprocessingMethod
        
        start_time = time.time()
        advanced_processor = AdvancedPreprocessor(
            primary_method=PreprocessingMethod.UNET,
            fallback_methods=[PreprocessingMethod.OTSU],
            target_size=(224, 224)
        )
        processed_advanced, info_advanced = advanced_processor.preprocess_image(original, "test_image")
        advanced_time = time.time() - start_time
        
        print(f"   ✓ Success - Time: {advanced_time:.2f}s")
        print(f"   ✓ Output shape: {processed_advanced.shape}")
        print(f"   ✓ Final method: {info_advanced.get('final_method', 'unknown')}")
        print(f"   ✓ Methods tried: {info_advanced.get('methods_tried', [])}")
        print(f"   ✓ Success: {info_advanced.get('success', False)}")
        
        # Save result
        cv2.imwrite(os.path.join(output_dir, f"{filename}_advanced.png"), processed_advanced)
        
    except Exception as e:
        print(f"   ✗ Advanced method failed: {e}")
    
    print(f"\n✅ Test completed! Results saved to: {output_dir}")

def batch_comparison(count=3):
    """Compare methods on multiple images"""
    
    print(f"\n=== Batch Comparison ({count} images) ===")
    
    # Find images
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    image_files = []
    for ext in ['*.png', '*.PNG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        image_files.extend(files)
    
    if len(image_files) > count:
        image_files = image_files[:count]
    
    print(f"Processing {len(image_files)} images...")
    
    # Initialize processors
    try:
        from image_preprocessing import ImagePreprocessor
        from advanced_preprocessing import AdvancedPreprocessor, PreprocessingMethod
        
        traditional = ImagePreprocessor(final_size=224)
        advanced = AdvancedPreprocessor(
            primary_method=PreprocessingMethod.UNET,
            fallback_methods=[PreprocessingMethod.OTSU],
            target_size=(224, 224)
        )
        
        results = {
            'traditional': {'success': 0, 'failed': 0, 'times': []},
            'advanced': {'success': 0, 'failed': 0, 'times': [], 'methods': []}
        }
        
        for i, image_path in enumerate(image_files):
            print(f"\nImage {i+1}: {os.path.basename(image_path)}")
            
            image = cv2.imread(image_path)
            if image is None:
                print("  Could not load image")
                continue
            
            # Test traditional
            try:
                start = time.time()
                _, _ = traditional.preprocess_image(image)
                time_taken = time.time() - start
                
                results['traditional']['success'] += 1
                results['traditional']['times'].append(time_taken)
                print(f"  Traditional: ✓ {time_taken:.2f}s")
                
            except Exception as e:
                results['traditional']['failed'] += 1
                print(f"  Traditional: ✗ {str(e)[:50]}")
            
            # Test advanced
            try:
                start = time.time()
                _, info = advanced.preprocess_image(image, f"image_{i+1}")
                time_taken = time.time() - start
                
                results['advanced']['success'] += 1
                results['advanced']['times'].append(time_taken)
                results['advanced']['methods'].append(info.get('final_method', 'unknown'))
                print(f"  Advanced: ✓ {time_taken:.2f}s ({info.get('final_method', 'unknown')})")
                
            except Exception as e:
                results['advanced']['failed'] += 1
                print(f"  Advanced: ✗ {str(e)[:50]}")
        
        # Print summary
        print(f"\n=== Batch Results Summary ===")
        for method, data in results.items():
            if data['times']:
                avg_time = np.mean(data['times'])
                success_rate = data['success'] / (data['success'] + data['failed']) * 100
                print(f"{method.capitalize()}:")
                print(f"  Success rate: {success_rate:.1f}%")
                print(f"  Average time: {avg_time:.2f}s")
                if method == 'advanced' and data['methods']:
                    from collections import Counter
                    method_counts = Counter(data['methods'])
                    print(f"  Methods used: {dict(method_counts)}")
        
    except Exception as e:
        print(f"Batch comparison failed: {e}")

if __name__ == "__main__":
    # Run tests
    test_traditional_vs_ai()
    batch_comparison(count=3)
    
    print("\n🎉 All tests completed!")
    print("Check the 'test_results' folder for output images.")
