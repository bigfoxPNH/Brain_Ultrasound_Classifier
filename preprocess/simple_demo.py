"""
Simple demo to test basic preprocessing functionality
"""

import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from pathlib import Path

# Import our basic preprocessing
from image_preprocessing import ImagePreprocessor

def test_basic_preprocessing():
    """Test basic preprocessing with traditional methods"""
    
    # Find sample images
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    # Get first available image
    image_path = None
    for ext in ['*.png', '*.PNG', '*.jpg', '*.JPG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        if files:
            image_path = files[0]
            break
    
    if image_path is None:
        print("No sample images found in Downloads/Unqualified_PNG")
        return
    
    print(f"Processing image: {os.path.basename(image_path)}")
    
    # Load image
    original = cv2.imread(image_path)
    if original is None:
        print(f"Could not load image: {image_path}")
        return
    
    print(f"Original image shape: {original.shape}")
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(final_size=224)
    
    # Process image
    try:
        processed, info = preprocessor.preprocess_image(original)
        print(f"Processing successful!")
        print(f"Processed image shape: {processed.shape}")
        print(f"Processing info: {info}")
        
        # Create comparison
        create_simple_comparison(original, processed, image_path)
        
        return True
        
    except Exception as e:
        print(f"Processing failed: {e}")
        return False

def create_simple_comparison(original, processed, image_path):
    """Create simple before/after comparison"""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    if len(original.shape) == 3:
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    else:
        original_rgb = original
    
    axes[0].imshow(original_rgb, cmap='gray' if len(original.shape) == 2 else None)
    axes[0].set_title(f'Original\nShape: {original.shape}')
    axes[0].axis('off')
    
    # Processed image
    axes[1].imshow(processed, cmap='gray')
    axes[1].set_title(f'Processed\nShape: {processed.shape}')
    axes[1].axis('off')
    
    plt.suptitle(f'Basic Preprocessing: {os.path.basename(image_path)}', fontsize=14)
    plt.tight_layout()
    
    # Save comparison
    output_dir = os.path.join(os.path.dirname(__file__), "demo_results")
    os.makedirs(output_dir, exist_ok=True)
    
    filename = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{filename}_basic_comparison.png")
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Comparison saved to: {output_path}")
    
    plt.show()

def batch_test(count=5):
    """Test batch processing with traditional methods"""
    
    print(f"\n=== Batch Processing Test ({count} images) ===")
    
    # Find images
    home_dir = os.path.expanduser("~")
    sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    image_files = []
    for ext in ['*.png', '*.PNG', '*.jpg', '*.JPG']:
        files = glob.glob(os.path.join(sample_dir, ext))
        image_files.extend(files)
    
    if not image_files:
        print("No images found for batch processing")
        return
    
    # Limit to requested count
    if len(image_files) > count:
        image_files = image_files[:count]
    
    print(f"Processing {len(image_files)} images...")
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(final_size=224)
    
    # Process each image
    results = {
        'successful': 0,
        'failed': 0,
        'processing_times': [],
        'shapes': []
    }
    
    for i, image_path in enumerate(image_files):
        try:
            import time
            start_time = time.time()
            
            # Load and process
            image = cv2.imread(image_path)
            if image is None:
                results['failed'] += 1
                continue
            
            processed, info = preprocessor.preprocess_image(image)
            
            # Record results
            processing_time = time.time() - start_time
            results['processing_times'].append(processing_time)
            results['shapes'].append(processed.shape)
            results['successful'] += 1
            
            print(f"  ✓ {os.path.basename(image_path)} - {processing_time:.2f}s")
            
        except Exception as e:
            print(f"  ✗ {os.path.basename(image_path)} - Error: {e}")
            results['failed'] += 1
    
    # Print summary
    print(f"\n=== Batch Results ===")
    print(f"Successful: {results['successful']}")
    print(f"Failed: {results['failed']}")
    if results['processing_times']:
        avg_time = np.mean(results['processing_times'])
        print(f"Average processing time: {avg_time:.2f}s")
    print(f"Output shapes: {set(results['shapes'])}")
    
    return results

if __name__ == "__main__":
    print("Simple Preprocessing Demo")
    print("========================")
    
    print("\n1. Testing basic preprocessing...")
    success = test_basic_preprocessing()
    
    if success:
        print("\n2. Testing batch processing...")
        batch_results = batch_test(count=3)
        
        if batch_results['successful'] > 0:
            print("\n✅ Basic preprocessing is working correctly!")
            print("You can now try the advanced AI methods.")
        else:
            print("\n❌ Batch processing failed. Check your image directory.")
    else:
        print("\n❌ Basic preprocessing failed. Check the error messages above.")
    
    print("\nDemo completed!")
