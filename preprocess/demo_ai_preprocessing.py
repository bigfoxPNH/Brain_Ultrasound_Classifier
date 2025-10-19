"""
Demo script for AI-based image preprocessing
Shows comparison between different methods
"""

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path

# Import our preprocessing modules
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from advanced_preprocessing import create_ai_preprocessor, PreprocessingMethod
    from image_preprocessing import ImagePreprocessor
except ImportError as e:
    print(f"Import error: {e}")
    print("Trying alternative import method...")
    try:
        # Alternative import for direct execution
        import advanced_preprocessing
        import image_preprocessing
        create_ai_preprocessor = advanced_preprocessing.create_ai_preprocessor
        PreprocessingMethod = advanced_preprocessing.PreprocessingMethod
        ImagePreprocessor = image_preprocessing.ImagePreprocessor
    except ImportError as e2:
        print(f"Alternative import also failed: {e2}")
        print("Running with basic functionality only...")
        create_ai_preprocessor = None
        ImagePreprocessor = None

def compare_methods_demo(image_path: str = None, save_comparison: bool = True):
    """
    Compare different preprocessing methods on a single image
    """
    # Use sample image if none provided
    if image_path is None:
        home_dir = os.path.expanduser("~")
        sample_dir = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
        
        # Get first available image
        for ext in ['*.png', '*.PNG']:
            import glob
            files = glob.glob(os.path.join(sample_dir, ext))
            if files:
                image_path = files[0]
                break
        
        if image_path is None:
            print("No sample images found. Please provide an image path.")
            return
    
    print(f"Processing image: {os.path.basename(image_path)}")
    
    # Load image
    original = cv2.imread(image_path)
    if original is None:
        print(f"Could not load image: {image_path}")
        return
    
    # Initialize different preprocessors
    methods = {
        'Original': None,
    }

    # Add traditional method if available
    if ImagePreprocessor:
        methods['Traditional (Otsu)'] = ImagePreprocessor(final_size=224)

    # Add AI methods if available
    if create_ai_preprocessor:
        methods['AI U-Net'] = create_ai_preprocessor(method="unet")
        methods['AI YOLO'] = create_ai_preprocessor(method="yolo")
    
    # Process with each method
    results = {}
    processing_info = {}
    
    for method_name, processor in methods.items():
        if method_name == 'Original':
            # Just resize original for comparison
            resized = cv2.resize(original, (224, 224))
            results[method_name] = resized
            processing_info[method_name] = {'success': True, 'method': 'none'}
        else:
            try:
                print(f"Processing with {method_name}...")
                processed, info = processor.preprocess_image(original)
                results[method_name] = processed
                processing_info[method_name] = info
                
                success_status = "✓" if info.get('success', False) else "✗"
                final_method = info.get('final_method', 'unknown')
                print(f"  {success_status} Final method used: {final_method}")
                
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                # Create placeholder
                results[method_name] = np.ones((224, 224), dtype=np.uint8) * 128
                processing_info[method_name] = {'success': False, 'error': str(e)}
    
    # Create comparison visualization
    if save_comparison:
        create_comparison_plot(results, processing_info, image_path)
    
    return results, processing_info

def create_comparison_plot(results: dict, info: dict, original_path: str):
    """Create and save comparison plot"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Preprocessing Comparison: {os.path.basename(original_path)}', fontsize=16)
    
    axes = axes.flatten()
    
    for i, (method_name, image) in enumerate(results.items()):
        if i >= 4:  # Only show first 4 methods
            break
            
        ax = axes[i]
        
        # Convert BGR to RGB for matplotlib if needed
        if len(image.shape) == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            display_image = image
        
        ax.imshow(display_image, cmap='gray' if len(image.shape) == 2 else None)
        
        # Create title with method info
        success = info[method_name].get('success', True)
        final_method = info[method_name].get('final_method', method_name.lower())
        status = "✓" if success else "✗"
        
        title = f"{method_name}\n{status} Method: {final_method}"
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    
    # Save comparison
    output_dir = os.path.join(os.path.dirname(__file__), "comparison_results")
    os.makedirs(output_dir, exist_ok=True)
    
    filename = os.path.splitext(os.path.basename(original_path))[0]
    output_path = os.path.join(output_dir, f"{filename}_comparison.png")
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Comparison saved to: {output_path}")
    
    plt.show()

def batch_demo(sample_count: int = 10):
    """
    Demo batch processing with AI methods
    """
    print(f"\n=== Batch Processing Demo ({sample_count} images) ===")
    
    # Test different configurations
    configs = [
        ("U-Net Primary", "unet"),
        ("YOLO Primary", "yolo"),
        ("Traditional Only", "otsu")
    ]
    
    results_summary = {}
    
    for config_name, method in configs:
        print(f"\nTesting configuration: {config_name}")
        print("-" * 40)
        
        try:
            preprocessor = create_ai_preprocessor(method=method)
            results = preprocessor.process_batch(
                sample_count=sample_count,
                save_reports=True
            )
            
            results_summary[config_name] = {
                'success_rate': results.get('success_rate', 0),
                'avg_time': results.get('avg_processing_time', 0),
                'method_usage': results.get('method_usage', {})
            }
            
            print(f"Success rate: {results['success_rate']:.1f}%")
            print(f"Average time: {results['avg_processing_time']:.2f}s")
            print(f"Methods used: {results['method_usage']}")
            
        except Exception as e:
            print(f"Configuration failed: {e}")
            results_summary[config_name] = {'error': str(e)}
    
    # Print summary comparison
    print(f"\n=== Summary Comparison ===")
    print(f"{'Configuration':<20} {'Success Rate':<12} {'Avg Time':<10} {'Primary Method'}")
    print("-" * 60)
    
    for config_name, results in results_summary.items():
        if 'error' not in results:
            success_rate = f"{results['success_rate']:.1f}%"
            avg_time = f"{results['avg_time']:.2f}s"
            primary_method = max(results['method_usage'].items(), key=lambda x: x[1])[0] if results['method_usage'] else 'N/A'
            print(f"{config_name:<20} {success_rate:<12} {avg_time:<10} {primary_method}")
        else:
            print(f"{config_name:<20} {'ERROR':<12} {'N/A':<10} {results['error'][:20]}")

def install_requirements():
    """
    Check and install required packages
    """
    required_packages = [
        'torch',
        'torchvision', 
        'yolov5',
        'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        
        print("\nTo install missing packages, run:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True

if __name__ == "__main__":
    print("AI-based Image Preprocessing Demo")
    print("=================================")
    
    # Check requirements
    if not install_requirements():
        print("\nPlease install missing packages and try again.")
        exit(1)
    
    print("\nDemo Options:")
    print("1. Single image comparison (all methods)")
    print("2. Batch processing demo")
    print("3. Both")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice in ['1', '3']:
        print("\n=== Single Image Comparison ===")
        try:
            results, info = compare_methods_demo()
            print("Single image comparison completed!")
        except Exception as e:
            print(f"Single image demo failed: {e}")
    
    if choice in ['2', '3']:
        print("\n=== Batch Processing Demo ===")
        try:
            batch_demo(sample_count=5)
            print("Batch processing demo completed!")
        except Exception as e:
            print(f"Batch demo failed: {e}")
    
    print("\nDemo completed! Check the output directories for results.")
