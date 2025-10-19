"""
Advanced Skull Segmentation Module
Specialized for precise skull boundary detection and extraction from ultrasound images
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging
from scipy import ndimage
from skimage import morphology, measure, filters
from skimage.segmentation import active_contour
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

class SkullSegmentator:
    """
    Advanced skull segmentation using multiple techniques:
    1. Edge-based detection
    2. Intensity-based thresholding  
    3. Morphological operations
    4. Active contour refinement
    """
    
    def __init__(self, 
                 min_skull_area: int = 5000,
                 max_skull_area: int = 200000,
                 edge_threshold: float = 0.1,
                 morphology_kernel_size: int = 5):
        """
        Initialize skull segmentator
        
        Args:
            min_skull_area: Minimum area for valid skull region
            max_skull_area: Maximum area for valid skull region  
            edge_threshold: Threshold for edge detection
            morphology_kernel_size: Kernel size for morphological operations
        """
        self.min_skull_area = min_skull_area
        self.max_skull_area = max_skull_area
        self.edge_threshold = edge_threshold
        self.morphology_kernel_size = morphology_kernel_size
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for skull detection"""
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Normalize intensity
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        
        # Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        
        return enhanced
    
    def detect_skull_edges(self, image: np.ndarray) -> np.ndarray:
        """Detect skull edges using multiple edge detection methods"""
        
        # Method 1: Canny edge detection
        edges_canny = cv2.Canny(image, 50, 150, apertureSize=3)
        
        # Method 2: Sobel edge detection
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
        sobel_magnitude = np.uint8(sobel_magnitude / sobel_magnitude.max() * 255)
        
        # Method 3: Laplacian edge detection
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        laplacian = np.uint8(np.absolute(laplacian))
        
        # Combine edge detection results
        combined_edges = cv2.bitwise_or(edges_canny, sobel_magnitude)
        combined_edges = cv2.bitwise_or(combined_edges, laplacian)
        
        return combined_edges
    
    def find_skull_contour(self, edges: np.ndarray, original_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """Find the main skull contour from edge image"""
        
        # Apply morphological operations to connect broken edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                         (self.morphology_kernel_size, self.morphology_kernel_size))
        
        # Close gaps in edges
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Fill holes
        filled = ndimage.binary_fill_holes(closed).astype(np.uint8) * 255
        
        # Find contours
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # Filter contours by area and shape
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_skull_area <= area <= self.max_skull_area:
                # Check if contour is roughly oval/circular
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                
                # Skull should have reasonable solidity (not too irregular)
                if solidity > 0.6:
                    valid_contours.append((contour, area))
        
        if not valid_contours:
            return None
            
        # Select the largest valid contour (most likely to be skull)
        skull_contour = max(valid_contours, key=lambda x: x[1])[0]
        
        return skull_contour
    
    def refine_contour_with_active_contour(self, image: np.ndarray, initial_contour: np.ndarray) -> np.ndarray:
        """Refine contour using active contour (snake) algorithm"""
        
        try:
            # Convert contour to coordinate format for active contour
            contour_points = initial_contour.reshape(-1, 2)
            
            # Ensure we have enough points
            if len(contour_points) < 10:
                return initial_contour
                
            # Sample points evenly around the contour
            num_points = min(100, len(contour_points))
            indices = np.linspace(0, len(contour_points)-1, num_points, dtype=int)
            sampled_points = contour_points[indices]
            
            # Apply active contour
            refined_contour = active_contour(
                filters.gaussian(image, 2),
                sampled_points,
                alpha=0.015,
                beta=10,
                gamma=0.001,
                max_iterations=100
            )
            
            # Convert back to OpenCV contour format
            refined_contour = refined_contour.astype(np.int32)
            refined_contour = refined_contour.reshape(-1, 1, 2)
            
            return refined_contour
            
        except Exception as e:
            logger.warning(f"Active contour refinement failed: {e}")
            return initial_contour
    
    def segment_skull(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Main skull segmentation function
        
        Returns:
            skull_mask: Binary mask of skull region (or None if failed)
            info: Dictionary with segmentation information
        """
        
        info = {
            'success': False,
            'method': 'skull_segmentation',
            'skull_area': 0,
            'contour_points': 0,
            'bbox': None
        }
        
        try:
            # Preprocess image
            processed = self.preprocess_image(image)
            
            # Detect edges
            edges = self.detect_skull_edges(processed)
            
            # Find skull contour
            skull_contour = self.find_skull_contour(edges, image.shape[:2])
            
            if skull_contour is None:
                logger.warning("No valid skull contour found")
                return None, info
            
            # Refine contour
            refined_contour = self.refine_contour_with_active_contour(processed, skull_contour)
            
            # Create mask from contour
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [refined_contour], 255)
            
            # Calculate bounding box
            x, y, w, h = cv2.boundingRect(refined_contour)
            
            # Update info
            info.update({
                'success': True,
                'skull_area': cv2.contourArea(refined_contour),
                'contour_points': len(refined_contour),
                'bbox': (x, y, w, h),
                'contour': refined_contour
            })
            
            logger.info(f"Skull segmentation successful: area={info['skull_area']:.0f}, bbox=({x},{y},{w},{h})")
            
            return mask, info
            
        except Exception as e:
            logger.error(f"Skull segmentation failed: {e}")
            return None, info
    
    def extract_skull_region(self, image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Extract and crop skull region to target size
        
        Args:
            image: Input image
            target_size: Target output size (width, height)
            
        Returns:
            cropped_image: Cropped skull region (or None if failed)
            info: Processing information
        """
        
        # Get skull mask
        skull_mask, seg_info = self.segment_skull(image)
        
        if skull_mask is None or not seg_info['success']:
            return None, seg_info
        
        # Get bounding box
        x, y, w, h = seg_info['bbox']
        
        # Add padding around skull
        padding = 20
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(image.shape[1], x + w + padding)
        y_end = min(image.shape[0], y + h + padding)
        
        # Crop image to skull region
        if len(image.shape) == 3:
            cropped = image[y_start:y_end, x_start:x_end]
        else:
            cropped = image[y_start:y_end, x_start:x_end]
        
        # Resize to target size while maintaining aspect ratio
        h_crop, w_crop = cropped.shape[:2]
        
        # Calculate scaling to fit target size
        scale = min(target_size[0] / w_crop, target_size[1] / h_crop)
        
        new_w = int(w_crop * scale)
        new_h = int(h_crop * scale)
        
        # Resize
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Create final image with padding to exact target size
        final_image = np.zeros((*target_size[::-1], resized.shape[2] if len(resized.shape) == 3 else 1), dtype=resized.dtype)
        if len(resized.shape) == 2:
            final_image = np.zeros(target_size[::-1], dtype=resized.dtype)
        
        # Center the resized image
        y_offset = (target_size[1] - new_h) // 2
        x_offset = (target_size[0] - new_w) // 2
        
        if len(resized.shape) == 3:
            final_image[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        else:
            final_image[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        # Update info
        seg_info.update({
            'crop_bbox': (x_start, y_start, x_end - x_start, y_end - y_start),
            'original_crop_size': (w_crop, h_crop),
            'scale_factor': scale,
            'final_size': target_size,
            'padding_offset': (x_offset, y_offset)
        })
        
        return final_image, seg_info


def create_skull_segmentator(**kwargs) -> SkullSegmentator:
    """Factory function to create skull segmentator"""
    return SkullSegmentator(**kwargs)
