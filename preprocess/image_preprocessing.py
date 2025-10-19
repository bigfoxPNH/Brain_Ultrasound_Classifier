"""
Image Preprocessing Module for Medical Image Analysis
Includes content region extraction, normalization, and enhancement functions
"""

import cv2
import numpy as np
import os
import glob
from typing import Tuple, Optional, List
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Comprehensive image preprocessing class for medical images
    """
    
    def __init__(self, 
                 intermediate_size: int = 256,
                 final_size: int = 224,
                 gaussian_sigma: float = 0.6,
                 clahe_clip_limit: float = 2.0,
                 clahe_tile_grid_size: Tuple[int, int] = (8, 8)):
        """
        Initialize the preprocessor with default parameters
        
        Args:
            intermediate_size: Size for intermediate resizing (default: 256)
            final_size: Final output size after center crop (default: 224)
            gaussian_sigma: Sigma value for Gaussian blur (default: 0.6)
            clahe_clip_limit: Clip limit for CLAHE (default: 2.0)
            clahe_tile_grid_size: Tile grid size for CLAHE (default: (8, 8))
        """
        self.intermediate_size = intermediate_size
        self.final_size = final_size
        self.gaussian_sigma = gaussian_sigma
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        
        # Initialize CLAHE object
        self.clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size
        )
    
    def otsu_threshold_and_crop(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Apply Otsu thresholding to separate foreground from background
        and find the tightest bounding box for cropping
        
        Args:
            image: Input grayscale image
            
        Returns:
            Tuple of (cropped_image, crop_info)
        """
        if len(image.shape) == 3:
            # Convert to grayscale if needed
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Otsu thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours to get bounding box
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            logger.warning("No contours found, returning original image")
            return image, {"bbox": None, "otsu_threshold": None}
        
        # Get the largest contour (assuming it's the main content)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Crop the image using bounding box
        if len(image.shape) == 3:
            cropped = image[y:y+h, x:x+w]
        else:
            cropped = image[y:y+h, x:x+w]
        
        crop_info = {
            "bbox": (x, y, w, h),
            "original_shape": image.shape,
            "cropped_shape": cropped.shape
        }
        
        logger.info(f"Cropped image from {image.shape} to {cropped.shape}")
        return cropped, crop_info
    
    def pad_to_square(self, image: np.ndarray, pad_value: int = 0) -> np.ndarray:
        """
        Pad image to make it square
        
        Args:
            image: Input image
            pad_value: Value to use for padding (default: 0 for black)
            
        Returns:
            Square padded image
        """
        h, w = image.shape[:2]
        max_dim = max(h, w)
        
        # Calculate padding
        pad_h = (max_dim - h) // 2
        pad_w = (max_dim - w) // 2
        
        # Handle odd differences
        pad_h_extra = (max_dim - h) % 2
        pad_w_extra = (max_dim - w) % 2
        
        if len(image.shape) == 3:
            padded = cv2.copyMakeBorder(
                image,
                pad_h, pad_h + pad_h_extra,
                pad_w, pad_w + pad_w_extra,
                cv2.BORDER_CONSTANT,
                value=[pad_value, pad_value, pad_value]
            )
        else:
            padded = cv2.copyMakeBorder(
                image,
                pad_h, pad_h + pad_h_extra,
                pad_w, pad_w + pad_w_extra,
                cv2.BORDER_CONSTANT,
                value=pad_value
            )
        
        return padded
    
    def resize_and_center_crop(self, image: np.ndarray) -> np.ndarray:
        """
        Resize to intermediate size and then center crop to final size
        
        Args:
            image: Input square image
            
        Returns:
            Resized and center-cropped image
        """
        # Resize to intermediate size
        resized = cv2.resize(image, (self.intermediate_size, self.intermediate_size))
        
        # Center crop to final size
        if self.final_size >= self.intermediate_size:
            logger.warning(f"Final size ({self.final_size}) >= intermediate size ({self.intermediate_size})")
            return resized
        
        crop_margin = (self.intermediate_size - self.final_size) // 2
        cropped = resized[
            crop_margin:crop_margin + self.final_size,
            crop_margin:crop_margin + self.final_size
        ]
        
        return cropped
    
    def apply_gaussian_blur(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian blur for noise reduction
        
        Args:
            image: Input image
            
        Returns:
            Blurred image
        """
        # Calculate kernel size based on sigma (should be odd)
        kernel_size = int(2 * np.ceil(2 * self.gaussian_sigma) + 1)
        
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), self.gaussian_sigma)
        return blurred
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input image (grayscale or color)
            
        Returns:
            Enhanced image with improved local contrast
        """
        if len(image.shape) == 3:
            # For color images, convert to LAB and apply CLAHE to L channel
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # For grayscale images, apply CLAHE directly
            enhanced = self.clahe.apply(image)
        
        return enhanced
    
    def preprocess_image(self, image: np.ndarray, 
                        apply_otsu_crop: bool = True,
                        apply_blur: bool = True,
                        apply_clahe_enhancement: bool = True) -> Tuple[np.ndarray, dict]:
        """
        Complete preprocessing pipeline
        
        Args:
            image: Input image
            apply_otsu_crop: Whether to apply Otsu thresholding and cropping
            apply_blur: Whether to apply Gaussian blur
            apply_clahe_enhancement: Whether to apply CLAHE enhancement
            
        Returns:
            Tuple of (processed_image, processing_info)
        """
        processing_info = {}
        processed = image.copy()
        
        # Step 1: Otsu thresholding and cropping (optional)
        if apply_otsu_crop:
            processed, crop_info = self.otsu_threshold_and_crop(processed)
            processing_info["crop_info"] = crop_info
        
        # Step 2: Pad to square
        processed = self.pad_to_square(processed)
        processing_info["padded_shape"] = processed.shape
        
        # Step 3: Resize and center crop
        processed = self.resize_and_center_crop(processed)
        processing_info["final_shape"] = processed.shape
        
        # Step 4: Gaussian blur for noise reduction (optional)
        if apply_blur:
            processed = self.apply_gaussian_blur(processed)
            processing_info["gaussian_blur_applied"] = True
        
        # Step 5: CLAHE enhancement (optional)
        if apply_clahe_enhancement:
            processed = self.apply_clahe(processed)
            processing_info["clahe_applied"] = True
        
        return processed, processing_info


def preprocess_single_image(image_path: str, 
                          output_path: Optional[str] = None,
                          **kwargs) -> Tuple[np.ndarray, dict]:
    """
    Convenience function to preprocess a single image from file
    
    Args:
        image_path: Path to input image
        output_path: Optional path to save processed image
        **kwargs: Additional arguments for ImagePreprocessor
        
    Returns:
        Tuple of (processed_image, processing_info)
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(**kwargs)
    
    # Process image
    processed, info = preprocessor.preprocess_image(image)
    
    # Save if output path provided
    if output_path:
        cv2.imwrite(output_path, processed)
        logger.info(f"Processed image saved to {output_path}")
    
    return processed, info


def process_unqualified_images(input_folder: str = None,
                              output_folder: str = None,
                              **preprocessor_kwargs) -> None:
    """
    Process all images from Unqualified_PNG folder

    Args:
        input_folder: Path to input folder (default: Downloads/Unqualified_PNG)
        output_folder: Path to output folder (default: preprocess/processed_images)
        **preprocessor_kwargs: Additional arguments for ImagePreprocessor
    """
    # Set default paths
    if input_folder is None:
        # Get the user's home directory and construct path to Downloads/Unqualified_PNG
        home_dir = os.path.expanduser("~")
        input_folder = os.path.join(home_dir, "Downloads", "Unqualified_PNG")

    if output_folder is None:
        # Create output folder in the current directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        output_folder = os.path.join(current_dir, "processed_images")

    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Initialize preprocessor
    preprocessor = ImagePreprocessor(**preprocessor_kwargs)

    # Get all PNG files from input folder
    image_extensions = ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']
    image_files = []

    for extension in image_extensions:
        pattern = os.path.join(input_folder, extension)
        image_files.extend(glob.glob(pattern))

    if not image_files:
        logger.warning(f"No image files found in {input_folder}")
        return

    logger.info(f"Found {len(image_files)} images to process")

    # Process each image
    processed_count = 0
    failed_count = 0

    for i, image_path in enumerate(image_files):
        try:
            # Get filename without extension
            filename = os.path.basename(image_path)
            name_without_ext = os.path.splitext(filename)[0]

            # Load image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not load image: {image_path}")
                failed_count += 1
                continue

            # Process image
            processed, info = preprocessor.preprocess_image(image)

            # Save processed image
            output_path = os.path.join(output_folder, f"{name_without_ext}_processed.png")
            success = cv2.imwrite(output_path, processed)

            if success:
                processed_count += 1
                if (i + 1) % 50 == 0:  # Log progress every 50 images
                    logger.info(f"Processed {i + 1}/{len(image_files)} images")
            else:
                logger.error(f"Failed to save processed image: {output_path}")
                failed_count += 1

        except Exception as e:
            logger.error(f"Error processing {image_path}: {str(e)}")
            failed_count += 1

    logger.info(f"Processing completed!")
    logger.info(f"Successfully processed: {processed_count} images")
    logger.info(f"Failed: {failed_count} images")
    logger.info(f"Output directory: {output_folder}")


def process_sample_images(input_folder: str = None,
                         output_folder: str = None,
                         sample_count: int = 10,
                         **preprocessor_kwargs) -> None:
    """
    Process a sample of images for testing purposes

    Args:
        input_folder: Path to input folder
        output_folder: Path to output folder
        sample_count: Number of sample images to process
        **preprocessor_kwargs: Additional arguments for ImagePreprocessor
    """
    # Set default paths
    if input_folder is None:
        home_dir = os.path.expanduser("~")
        input_folder = os.path.join(home_dir, "Downloads", "Unqualified_PNG")

    if output_folder is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        output_folder = os.path.join(current_dir, "sample_processed")

    # Create output directory
    os.makedirs(output_folder, exist_ok=True)

    # Get sample of image files
    image_files = []
    for extension in ['*.png', '*.PNG']:
        pattern = os.path.join(input_folder, extension)
        image_files.extend(glob.glob(pattern))

    if not image_files:
        logger.warning(f"No image files found in {input_folder}")
        return

    # Take a sample
    import random
    sample_files = random.sample(image_files, min(sample_count, len(image_files)))

    logger.info(f"Processing {len(sample_files)} sample images")

    # Initialize preprocessor
    preprocessor = ImagePreprocessor(**preprocessor_kwargs)

    # Process sample images
    for image_path in sample_files:
        try:
            filename = os.path.basename(image_path)
            name_without_ext = os.path.splitext(filename)[0]

            # Load and process
            image = cv2.imread(image_path)
            if image is None:
                continue

            processed, info = preprocessor.preprocess_image(image)

            # Save both original and processed for comparison
            original_output = os.path.join(output_folder, f"{name_without_ext}_original.png")
            processed_output = os.path.join(output_folder, f"{name_without_ext}_processed.png")

            cv2.imwrite(original_output, image)
            cv2.imwrite(processed_output, processed)

            logger.info(f"Processed sample: {filename}")

        except Exception as e:
            logger.error(f"Error processing sample {image_path}: {str(e)}")

    logger.info(f"Sample processing completed. Check {output_folder}")


if __name__ == "__main__":
    print("Image Preprocessing Module")
    print("Available functions:")
    print("1. process_unqualified_images() - Process all images from Unqualified_PNG")
    print("2. process_sample_images() - Process a sample of images for testing")
    print()

    # Example: Process a sample first to test
    print("Processing 5 sample images...")
    process_sample_images(sample_count=5)

    # Uncomment the line below to process all images
    # process_unqualified_images()
