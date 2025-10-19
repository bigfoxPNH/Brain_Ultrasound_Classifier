"""
Advanced Image Preprocessing with AI Integration
Combines traditional methods with AI-based skull detection and segmentation
"""

import os
import cv2
import numpy as np
import glob
from typing import Tuple, Optional, Dict, Any, List
import logging
from pathlib import Path
import json
from datetime import datetime

try:
    from .ai_preprocessing import AIPreprocessor, PreprocessingMethod
    from .image_preprocessing import ImagePreprocessor
except ImportError:
    # For direct execution
    from ai_preprocessing import AIPreprocessor, PreprocessingMethod
    from image_preprocessing import ImagePreprocessor

logger = logging.getLogger(__name__)

class AdvancedPreprocessor:
    """
    Advanced preprocessing system with multiple AI methods and fallback options
    """
    
    def __init__(self, 
                 primary_method: PreprocessingMethod = PreprocessingMethod.UNET,
                 fallback_methods: List[PreprocessingMethod] = None,
                 unet_model_path: Optional[str] = None,
                 yolo_model_path: Optional[str] = None,
                 target_size: Tuple[int, int] = (224, 224),
                 save_intermediate: bool = False):
        
        self.primary_method = primary_method
        self.fallback_methods = fallback_methods or [PreprocessingMethod.YOLO, PreprocessingMethod.OTSU]
        self.target_size = target_size
        self.save_intermediate = save_intermediate
        
        # Initialize processors
        self.processors = {}
        
        # AI Processors
        if primary_method in [PreprocessingMethod.UNET, PreprocessingMethod.YOLO]:
            self.processors['ai'] = AIPreprocessor(
                method=primary_method,
                unet_model_path=unet_model_path,
                yolo_model_path=yolo_model_path,
                target_size=target_size
            )
        
        # Traditional processor as fallback
        self.processors['traditional'] = ImagePreprocessor(final_size=target_size[0])
        
        logger.info(f"AdvancedPreprocessor initialized with primary method: {primary_method.value}")
    
    def preprocess_image(self, image: np.ndarray, image_name: str = "unknown") -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Preprocess image with AI methods and fallback options
        
        Args:
            image: Input image
            image_name: Name for logging and intermediate saving
            
        Returns:
            Tuple of (processed_image, processing_info)
        """
        info = {
            'image_name': image_name,
            'original_shape': image.shape,
            'timestamp': datetime.now().isoformat(),
            'methods_tried': [],
            'success': False
        }
        
        # Try primary method first
        methods_to_try = [self.primary_method] + self.fallback_methods
        
        for method in methods_to_try:
            try:
                info['methods_tried'].append(method.value)
                logger.info(f"Trying method: {method.value} for image: {image_name}")
                
                if method in [PreprocessingMethod.UNET, PreprocessingMethod.YOLO]:
                    # Use AI processor
                    if 'ai' in self.processors:
                        self.processors['ai'].method = method
                        processed, method_info = self.processors['ai'].preprocess_image(image)
                    else:
                        continue
                else:
                    # Use traditional processor
                    processed, method_info = self.processors['traditional'].preprocess_image(image)
                
                # Check if processing was successful
                if method_info.get('success', False) and processed is not None:
                    info.update({
                        'success': True,
                        'final_method': method.value,
                        'final_shape': processed.shape,
                        **method_info
                    })
                    
                    logger.info(f"Successfully processed {image_name} with method: {method.value}")
                    return processed, info
                    
            except Exception as e:
                logger.warning(f"Method {method.value} failed for {image_name}: {e}")
                continue
        
        # If all methods failed, return a default processed image
        logger.error(f"All preprocessing methods failed for {image_name}")
        default_processed = self._create_default_image()
        info.update({
            'success': False,
            'final_method': 'default',
            'final_shape': default_processed.shape,
            'error': 'All methods failed'
        })
        
        return default_processed, info
    
    def _create_default_image(self) -> np.ndarray:
        """Create a default image when all processing fails"""
        return np.ones(self.target_size, dtype=np.uint8) * 128
    
    def process_batch(self, 
                     input_folder: str = None,
                     output_folder: str = None,
                     sample_count: Optional[int] = None,
                     save_reports: bool = True) -> Dict[str, Any]:
        """
        Process a batch of images with detailed reporting
        
        Args:
            input_folder: Input folder path
            output_folder: Output folder path
            sample_count: Number of images to process (None for all)
            save_reports: Whether to save processing reports
            
        Returns:
            Processing summary
        """
        # Set default paths
        if input_folder is None:
            home_dir = os.path.expanduser("~")
            input_folder = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
        
        if output_folder is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            output_folder = os.path.join(current_dir, "ai_processed_images")
        
        # Create output directories
        os.makedirs(output_folder, exist_ok=True)
        
        if save_reports:
            reports_dir = os.path.join(output_folder, "reports")
            os.makedirs(reports_dir, exist_ok=True)
        
        # Get image files
        image_files = []
        for extension in ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']:
            pattern = os.path.join(input_folder, extension)
            image_files.extend(glob.glob(pattern))
        
        if not image_files:
            logger.warning(f"No image files found in {input_folder}")
            return {'error': 'No images found'}
        
        # Sample if requested
        if sample_count and sample_count < len(image_files):
            import random
            image_files = random.sample(image_files, sample_count)
        
        logger.info(f"Processing {len(image_files)} images with AI methods")
        
        # Processing statistics
        stats = {
            'total_images': len(image_files),
            'successful': 0,
            'failed': 0,
            'method_usage': {},
            'processing_times': [],
            'start_time': datetime.now().isoformat(),
            'reports': []
        }
        
        # Process each image
        for i, image_path in enumerate(image_files):
            try:
                start_time = datetime.now()
                
                # Load image
                filename = os.path.basename(image_path)
                name_without_ext = os.path.splitext(filename)[0]
                
                image = cv2.imread(image_path)
                if image is None:
                    logger.error(f"Could not load image: {image_path}")
                    stats['failed'] += 1
                    continue
                
                # Process image
                processed, info = self.preprocess_image(image, name_without_ext)
                
                # Save processed image
                output_path = os.path.join(output_folder, f"{name_without_ext}_ai_processed.png")
                success = cv2.imwrite(output_path, processed)
                
                if success and info['success']:
                    stats['successful'] += 1
                    
                    # Update method usage statistics
                    method = info.get('final_method', 'unknown')
                    stats['method_usage'][method] = stats['method_usage'].get(method, 0) + 1
                    
                else:
                    stats['failed'] += 1
                
                # Record processing time
                processing_time = (datetime.now() - start_time).total_seconds()
                stats['processing_times'].append(processing_time)
                
                # Save individual report
                if save_reports:
                    info['processing_time'] = processing_time
                    info['output_path'] = output_path
                    stats['reports'].append(info)
                
                # Log progress
                if (i + 1) % 25 == 0:
                    logger.info(f"Processed {i + 1}/{len(image_files)} images")
                    
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
                stats['failed'] += 1
        
        # Finalize statistics
        stats['end_time'] = datetime.now().isoformat()
        stats['avg_processing_time'] = np.mean(stats['processing_times']) if stats['processing_times'] else 0
        stats['success_rate'] = stats['successful'] / stats['total_images'] * 100
        
        # Save summary report
        if save_reports:
            summary_path = os.path.join(reports_dir, "processing_summary.json")
            with open(summary_path, 'w') as f:
                json.dump(stats, f, indent=2)
            
            logger.info(f"Processing summary saved to: {summary_path}")
        
        logger.info(f"Batch processing completed!")
        logger.info(f"Success rate: {stats['success_rate']:.1f}%")
        logger.info(f"Method usage: {stats['method_usage']}")
        
        return stats

def create_ai_preprocessor(method: str = "unet", 
                          unet_model: str = None,
                          yolo_model: str = None) -> AdvancedPreprocessor:
    """
    Factory function to create AI preprocessor with different configurations
    
    Args:
        method: Primary method ('unet', 'yolo', or 'otsu')
        unet_model: Path to U-Net model weights
        yolo_model: Path to YOLO model weights
        
    Returns:
        Configured AdvancedPreprocessor
    """
    method_enum = PreprocessingMethod(method.lower())
    
    return AdvancedPreprocessor(
        primary_method=method_enum,
        unet_model_path=unet_model,
        yolo_model_path=yolo_model,
        save_intermediate=True
    )

if __name__ == "__main__":
    print("Advanced AI-based Image Preprocessing")
    print("=====================================")
    print("Available methods:")
    print("1. U-Net Segmentation (most accurate)")
    print("2. YOLO Detection (fast and flexible)")  
    print("3. Traditional Otsu (fallback)")
    print()
    
    # Example usage
    print("Creating AI preprocessor with U-Net primary method...")
    preprocessor = create_ai_preprocessor(method="unet")
    
    print("Processing 5 sample images...")
    results = preprocessor.process_batch(sample_count=5, save_reports=True)
    
    print(f"Processing completed with {results.get('success_rate', 0):.1f}% success rate")
