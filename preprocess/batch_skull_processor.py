"""
Batch Skull Processing System
Automatically processes all images in Unqualified_PNG folder and extracts skull regions
"""

import cv2
import numpy as np
import os
import glob
import time
from datetime import datetime
from pathlib import Path
import logging
from typing import Tuple, List, Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ImprovedSkullSegmentator:
    """
    Improved skull segmentation specifically for ultrasound fetal head images
    """
    
    def __init__(self):
        self.min_skull_area = 8000
        self.max_skull_area = 200000
        self.target_size = (224, 224)
        
    def preprocess_for_skull_detection(self, image: np.ndarray) -> np.ndarray:
        """Enhanced preprocessing for better skull detection"""
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Normalize
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Enhance contrast with CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)
        
        return enhanced
    
    def detect_skull_boundary(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect skull boundary using advanced edge detection"""
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image, (5, 5), 1.5)
        
        # Multiple edge detection methods
        # 1. Canny with adaptive thresholds
        edges1 = cv2.Canny(blurred, 30, 100)
        
        # 2. Sobel edge detection
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobelx**2 + sobely**2)
        sobel_edges = np.uint8(sobel_combined / sobel_combined.max() * 255)
        
        # 3. Laplacian
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3)
        laplacian_edges = np.uint8(np.absolute(laplacian))
        
        # Combine all edge detection results
        combined_edges = cv2.bitwise_or(edges1, sobel_edges)
        combined_edges = cv2.bitwise_or(combined_edges, laplacian_edges)
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(combined_edges, 50, 255, cv2.THRESH_BINARY)
        
        return combined_edges, binary
    
    def find_skull_contour(self, binary_edges: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:
        """Find the main skull contour"""
        
        # Morphological operations to connect broken edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Close gaps
        closed = cv2.morphologyEx(binary_edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Fill holes
        filled = cv2.morphologyEx(closed, cv2.MORPH_FILL_HOLES, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filter and select best skull contour
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_skull_area <= area <= self.max_skull_area:
                # Check aspect ratio and circularity
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Calculate circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                else:
                    circularity = 0
                
                # Skull should be roughly circular/oval
                if 0.7 <= aspect_ratio <= 1.4 and circularity > 0.3:
                    valid_contours.append((contour, area, circularity))
        
        if not valid_contours:
            # If no valid contours, try with relaxed criteria
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > self.min_skull_area * 0.5:
                    valid_contours.append((contour, area, 0))
        
        if not valid_contours:
            return None
        
        # Select contour with best circularity and reasonable area
        best_contour = max(valid_contours, key=lambda x: (x[2], x[1]))[0]
        
        return best_contour
    
    def extract_skull_region(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Extract skull region from image"""
        
        info = {
            'success': False,
            'skull_area': 0,
            'bbox': None,
            'method': 'improved_skull_segmentation'
        }
        
        try:
            # Preprocess
            processed = self.preprocess_for_skull_detection(image)
            
            # Detect edges
            edges, binary = self.detect_skull_boundary(processed)
            
            # Find skull contour
            skull_contour = self.find_skull_contour(binary, image.shape[:2])
            
            if skull_contour is None:
                logger.warning("No skull contour found")
                return None, info
            
            # Get bounding box with padding
            x, y, w, h = cv2.boundingRect(skull_contour)
            
            # Add smart padding based on skull size
            padding_x = max(10, int(w * 0.1))
            padding_y = max(10, int(h * 0.1))
            
            x_start = max(0, x - padding_x)
            y_start = max(0, y - padding_y)
            x_end = min(image.shape[1], x + w + padding_x)
            y_end = min(image.shape[0], y + h + padding_y)
            
            # Crop image
            if len(image.shape) == 3:
                cropped = image[y_start:y_end, x_start:x_end]
            else:
                cropped = image[y_start:y_end, x_start:x_end]
            
            # Resize to target size maintaining aspect ratio
            h_crop, w_crop = cropped.shape[:2]
            
            if h_crop == 0 or w_crop == 0:
                return None, info
            
            # Calculate scale to fit target size
            scale = min(self.target_size[0] / w_crop, self.target_size[1] / h_crop)
            
            new_w = int(w_crop * scale)
            new_h = int(h_crop * scale)
            
            # Resize
            if new_w > 0 and new_h > 0:
                resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                return None, info
            
            # Create final image with padding to exact target size
            if len(resized.shape) == 3:
                final_image = np.zeros((*self.target_size[::-1], resized.shape[2]), dtype=resized.dtype)
            else:
                final_image = np.zeros(self.target_size[::-1], dtype=resized.dtype)
            
            # Center the resized image
            y_offset = (self.target_size[1] - new_h) // 2
            x_offset = (self.target_size[0] - new_w) // 2
            
            if len(resized.shape) == 3:
                final_image[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            else:
                final_image[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            # Update info
            info.update({
                'success': True,
                'skull_area': cv2.contourArea(skull_contour),
                'bbox': (x_start, y_start, x_end - x_start, y_end - y_start),
                'crop_size': (w_crop, h_crop),
                'scale_factor': scale,
                'final_size': self.target_size
            })
            
            return final_image, info
            
        except Exception as e:
            logger.error(f"Skull extraction failed: {e}")
            return None, info

class BatchSkullProcessor:
    """Batch processor for skull extraction from multiple images"""
    
    def __init__(self, input_folder: str, output_folder: str = None):
        self.input_folder = input_folder
        self.output_folder = output_folder or self.create_output_folder()
        self.segmentator = ImprovedSkullSegmentator()
        
        # Create output folder
        os.makedirs(self.output_folder, exist_ok=True)
        
    def create_output_folder(self) -> str:
        """Create timestamped output folder"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"Processed_Skulls_{timestamp}"
        
        # Create in same directory as input folder
        parent_dir = os.path.dirname(self.input_folder)
        output_path = os.path.join(parent_dir, folder_name)
        
        return output_path
    
    def find_images(self) -> List[str]:
        """Find all PNG images in input folder"""
        
        image_extensions = ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']
        image_files = []
        
        for ext in image_extensions:
            files = glob.glob(os.path.join(self.input_folder, ext))
            image_files.extend(files)
        
        return sorted(image_files)
    
    def process_single_image(self, image_path: str) -> Dict[str, Any]:
        """Process a single image"""
        
        result = {
            'filename': os.path.basename(image_path),
            'success': False,
            'processing_time': 0,
            'error': None,
            'output_path': None
        }
        
        try:
            start_time = time.time()
            
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                result['error'] = "Could not load image"
                return result
            
            # Extract skull region
            skull_region, info = self.segmentator.extract_skull_region(image)
            
            if skull_region is not None and info['success']:
                # Save processed image
                filename = os.path.splitext(os.path.basename(image_path))[0]
                output_filename = f"{filename}_skull.png"
                output_path = os.path.join(self.output_folder, output_filename)
                
                cv2.imwrite(output_path, skull_region)
                
                result.update({
                    'success': True,
                    'output_path': output_path,
                    'skull_area': info['skull_area'],
                    'bbox': info['bbox']
                })
                
            else:
                result['error'] = "Skull extraction failed"
            
            result['processing_time'] = time.time() - start_time
            
        except Exception as e:
            result['error'] = str(e)
            result['processing_time'] = time.time() - start_time
        
        return result
    
    def process_all_images(self) -> Dict[str, Any]:
        """Process all images in the input folder"""
        
        logger.info(f"Starting batch processing...")
        logger.info(f"Input folder: {self.input_folder}")
        logger.info(f"Output folder: {self.output_folder}")
        
        # Find all images
        image_files = self.find_images()
        
        if not image_files:
            logger.error("No images found in input folder")
            return {'success': False, 'error': 'No images found'}
        
        logger.info(f"Found {len(image_files)} images to process")
        
        # Process each image
        results = []
        successful = 0
        failed = 0
        
        for i, image_path in enumerate(image_files, 1):
            logger.info(f"Processing {i}/{len(image_files)}: {os.path.basename(image_path)}")
            
            result = self.process_single_image(image_path)
            results.append(result)
            
            if result['success']:
                successful += 1
                logger.info(f"  ✓ Success - {result['processing_time']:.2f}s")
            else:
                failed += 1
                logger.warning(f"  ✗ Failed: {result['error']}")
        
        # Summary
        summary = {
            'success': True,
            'total_images': len(image_files),
            'successful': successful,
            'failed': failed,
            'success_rate': successful / len(image_files) * 100,
            'output_folder': self.output_folder,
            'results': results
        }
        
        logger.info(f"\n=== Processing Complete ===")
        logger.info(f"Total images: {summary['total_images']}")
        logger.info(f"Successful: {summary['successful']}")
        logger.info(f"Failed: {summary['failed']}")
        logger.info(f"Success rate: {summary['success_rate']:.1f}%")
        logger.info(f"Output folder: {summary['output_folder']}")
        
        return summary

def main():
    """Main function to run batch skull processing"""
    
    # Set input folder path
    home_dir = os.path.expanduser("~")
    input_folder = os.path.join(home_dir, "Downloads", "Unqualified_PNG")
    
    # Check if input folder exists
    if not os.path.exists(input_folder):
        print(f"❌ Input folder not found: {input_folder}")
        return
    
    print[object Object] Skull Processing System")
    print("=" * 50)
    
    # Create processor
    processor = BatchSkullProcessor(input_folder)
    
    # Process all images
    summary = processor.process_all_images()
    
    if summary['success']:
        print(f"\n✅ Processing completed successfully!")
        print(f"📁 Check results in: {summary['output_folder']}")
    else:
        print(f"\n❌ Processing failed: {summary.get('error', 'Unknown error')}")

if __name__ == "__main__":
    main()
