"""
Test the new skull segmentation algorithm
"""

import cv2
import numpy as np
import os
import glob
import time
from pathlib import Path

def test_skull_segmentation():
    """Test the new skull segmentation algorithm"""
    
    print("Testing Advanced Skull Segmentation")
    print("===================================")
    
    # Import the new skull segmentation module
    try:
        from skull_segmentation import SkullSegmentator
        print("✓ Skull segmentation module imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import skull segmentation: {e}")
        return False
    
    # Find sample image
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    image_files = []
    for ext in ['*.png', '*.PNG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        image_files.extend(files)
    
    if not image_files:
        print("✗ No sample images found")
        return False
    
    image_path = image_files[0]
    print(f"Testing with: {os.path.basename(image_path)}")
    
    # Load image
    original = cv2.imread(image_path)
    if original is None:
        print("✗ Could not load image")
        return False
    
    print(f"Original image shape: {original.shape}")
    
    # Initialize skull segmentator
    segmentator = SkullSegmentator(
        min_skull_area=3000,
        max_skull_area=150000,
        edge_threshold=0.1,
        morphology_kernel_size=3
    )
    
    print("\n1. Testing skull mask generation...")
    start_time = time.time()
    
    try:
        skull_mask, mask_info = segmentator.segment_skull(original)
        mask_time = time.time() - start_time
        
        if skull_mask is not None and mask_info['success']:
            print(f"   ✓ Skull mask generated successfully - {mask_time:.2f}s")
            print(f"   ✓ Skull area: {mask_info['skull_area']:.0f} pixels")
            print(f"   ✓ Bounding box: {mask_info['bbox']}")
            print(f"   ✓ Contour points: {mask_info['contour_points']}")
        else:
            print(f"   ✗ Skull mask generation failed")
            return False
            
    except Exception as e:
        print(f"   ✗ Skull mask generation error: {e}")
        return False
    
    print("\n2. Testing skull region extraction...")
    start_time = time.time()
    
    try:
        skull_region, extract_info = segmentator.extract_skull_region(original, target_size=(224, 224))
        extract_time = time.time() - start_time
        
        if skull_region is not None and extract_info['success']:
            print(f"   ✓ Skull region extracted successfully - {extract_time:.2f}s")
            print(f"   ✓ Output shape: {skull_region.shape}")
            print(f"   ✓ Crop bbox: {extract_info['crop_bbox']}")
            print(f"   ✓ Scale factor: {extract_info['scale_factor']:.3f}")
        else:
            print(f"   ✗ Skull region extraction failed")
            return False
            
    except Exception as e:
        print(f"   ✗ Skull region extraction error: {e}")
        return False
    
    # Save results
    output_dir = os.path.join(os.path.dirname(__file__), "skull_test_results")
    os.makedirs(output_dir, exist_ok=True)
    
    filename = os.path.splitext(os.path.basename(image_path))[0]
    
    print("\n3. Saving results...")
    
    # Save skull mask
    mask_path = os.path.join(output_dir, f"{filename}_skull_mask.png")
    cv2.imwrite(mask_path, skull_mask)
    print(f"   ✓ Skull mask saved: {mask_path}")
    
    # Save extracted skull region
    skull_path = os.path.join(output_dir, f"{filename}_skull_region.png")
    cv2.imwrite(skull_path, skull_region)
    print(f"   ✓ Skull region saved: {skull_path}")
    
    # Create comparison image
    create_comparison_image(original, skull_mask, skull_region, 
                          os.path.join(output_dir, f"{filename}_skull_comparison.png"))
    
    return True

def create_comparison_image(original, mask, skull_region, output_path):
    """Create a comparison image showing original, mask, and extracted region"""
    
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        if len(original.shape) == 3:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        else:
            original_rgb = original
        
        axes[0].imshow(original_rgb, cmap='gray' if len(original.shape) == 2 else None)
        axes[0].set_title(f'Original\n{original.shape}')
        axes[0].axis('off')
        
        # Skull mask
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title(f'Skull Mask\n{mask.shape}')
        axes[1].axis('off')
        
        # Extracted skull region
        if len(skull_region.shape) == 3:
            skull_rgb = cv2.cvtColor(skull_region, cv2.COLOR_BGR2RGB)
        else:
            skull_rgb = skull_region
            
        axes[2].imshow(skull_rgb, cmap='gray' if len(skull_region.shape) == 2 else None)
        axes[2].set_title(f'Extracted Skull\n{skull_region.shape}')
        axes[2].axis('off')
        
        plt.suptitle('Advanced Skull Segmentation Results', fontsize=16)
        plt.tight_layout()
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Comparison image saved: {output_path}")
        
    except Exception as e:
        print(f"   ⚠ Could not create comparison image: {e}")

def test_multiple_images(count=3):
    """Test skull segmentation on multiple images"""
    
    print(f"\n=== Testing Multiple Images ({count}) ===")
    
    # Find images
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    image_files = []
    for ext in ['*.png', '*.PNG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        image_files.extend(files)
    
    if len(image_files) > count:
        image_files = image_files[:count]
    
    from skull_segmentation import SkullSegmentator
    segmentator = SkullSegmentator()
    
    results = {
        'successful': 0,
        'failed': 0,
        'processing_times': [],
        'skull_areas': []
    }
    
    for i, image_path in enumerate(image_files):
        print(f"\nImage {i+1}: {os.path.basename(image_path)}")
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                results['failed'] += 1
                print("  ✗ Could not load image")
                continue
            
            start_time = time.time()
            skull_region, info = segmentator.extract_skull_region(image, target_size=(224, 224))
            processing_time = time.time() - start_time
            
            if skull_region is not None and info['success']:
                results['successful'] += 1
                results['processing_times'].append(processing_time)
                results['skull_areas'].append(info['skull_area'])
                print(f"  ✓ Success - {processing_time:.2f}s - Area: {info['skull_area']:.0f}")
            else:
                results['failed'] += 1
                print(f"  ✗ Failed - {processing_time:.2f}s")
                
        except Exception as e:
            results['failed'] += 1
            print(f"  ✗ Error: {str(e)[:50]}")
    
    # Print summary
    print(f"\n=== Batch Test Summary ===")
    total = results['successful'] + results['failed']
    success_rate = results['successful'] / total * 100 if total > 0 else 0
    
    print(f"Success rate: {success_rate:.1f}% ({results['successful']}/{total})")
    
    if results['processing_times']:
        avg_time = np.mean(results['processing_times'])
        print(f"Average processing time: {avg_time:.2f}s")
        
    if results['skull_areas']:
        avg_area = np.mean(results['skull_areas'])
        print(f"Average skull area: {avg_area:.0f} pixels")
    
    return results

if __name__ == "__main__":
    # Test single image
    success = test_skull_segmentation()
    
    if success:
        print("\n✅ Single image test passed!")

        # Test multiple images
        batch_results = test_multiple_images(count=3)

        if batch_results['successful'] > 0:
            print("\n✅ Skull segmentation is working!")
            print("Check the 'skull_test_results' folder for detailed results.")
        else:
            print("\n❌ Batch testing failed.")
    else:
        print("\n❌ Single image test failed.")
    
    print("\nTest completed!")
