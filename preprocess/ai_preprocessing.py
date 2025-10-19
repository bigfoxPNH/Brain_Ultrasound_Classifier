"""
AI-based Image Preprocessing Module
Implements U-Net segmentation and YOLO detection for precise skull detection
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import logging
from enum import Enum

logger = logging.getLogger(__name__)

class PreprocessingMethod(Enum):
    """Available preprocessing methods"""
    OTSU = "otsu"
    UNET = "unet"
    YOLO = "yolo"

class UNet(nn.Module):
    """
    U-Net architecture for skull segmentation
    Lightweight version optimized for ultrasound images
    """
    
    def __init__(self, in_channels=1, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Down part of UNET
        for feature in features:
            self.downs.append(self._double_conv(in_channels, feature))
            in_channels = feature
        
        # Up part of UNET
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature*2, feature, kernel_size=2, stride=2,
                )
            )
            self.ups.append(self._double_conv(feature*2, feature))
        
        self.bottleneck = self._double_conv(features[-1], features[-1]*2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
    
    def _double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        skip_connections = []
        
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]
            
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:])
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)
        
        return torch.sigmoid(self.final_conv(x))

class YOLODetector:
    """
    Lightweight YOLO-based skull detector
    Uses pre-trained YOLOv5 with custom skull detection weights
    """
    
    def __init__(self, model_path: Optional[str] = None, confidence: float = 0.5):
        self.confidence = confidence
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path:
            self.load_model(model_path)
        else:
            # Use YOLOv5 nano for speed
            try:
                import yolov5
                # Fix for PyTorch 2.6 weights_only security restriction
                torch.serialization.add_safe_globals(['models.yolo.Model'])
                self.model = yolov5.load('yolov5n.pt', device=self.device)
                logger.info("Loaded YOLOv5 nano model")
            except ImportError:
                logger.warning("YOLOv5 not available. Install with: pip install yolov5")
            except Exception as e:
                logger.warning(f"YOLOv5 loading failed: {e}. Using fallback method.")
    
    def load_model(self, model_path: str):
        """Load custom trained YOLO model"""
        try:
            self.model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                      path=model_path, device=self.device)
            logger.info(f"Loaded custom YOLO model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
    
    def detect_skull(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect skull bounding box in image
        
        Returns:
            Tuple of (x1, y1, x2, y2) coordinates or None if not found
        """
        if self.model is None:
            logger.warning("YOLO model not loaded")
            return None
        
        try:
            results = self.model(image)
            detections = results.pandas().xyxy[0]
            
            # Filter for skull class (assuming class 0 or custom skull class)
            skull_detections = detections[detections['confidence'] >= self.confidence]
            
            if len(skull_detections) > 0:
                # Get the detection with highest confidence
                best_detection = skull_detections.loc[skull_detections['confidence'].idxmax()]
                return (int(best_detection['xmin']), int(best_detection['ymin']),
                       int(best_detection['xmax']), int(best_detection['ymax']))
            
            return None
            
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return None

class UNetSegmenter:
    """
    U-Net based skull segmentation
    Provides pixel-level accuracy for skull region extraction
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = UNet(in_channels=1, out_channels=1)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        if model_path:
            self.load_model(model_path)
        else:
            logger.warning("No pre-trained U-Net model provided. Using random weights.")
    
    def load_model(self, model_path: str):
        """Load pre-trained U-Net model"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            logger.info(f"Loaded U-Net model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load U-Net model: {e}")
    
    def segment_skull(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Segment skull region from image
        
        Returns:
            Binary mask where 1 = skull region, 0 = background
        """
        try:
            # Preprocess image
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Normalize to [0, 1]
            normalized = gray.astype(np.float32) / 255.0
            
            # Convert to tensor
            tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                output = self.model(tensor)
                mask = output.squeeze().cpu().numpy()
            
            # Convert to binary mask
            binary_mask = (mask > 0.5).astype(np.uint8)
            
            return binary_mask
            
        except Exception as e:
            logger.error(f"U-Net segmentation failed: {e}")
            return None

class AIPreprocessor:
    """
    Main AI-based preprocessing class
    Combines U-Net segmentation and YOLO detection with fallback to traditional methods
    """
    
    def __init__(self, 
                 method: PreprocessingMethod = PreprocessingMethod.UNET,
                 unet_model_path: Optional[str] = None,
                 yolo_model_path: Optional[str] = None,
                 target_size: Tuple[int, int] = (224, 224)):
        
        self.method = method
        self.target_size = target_size
        
        # Initialize models based on method
        if method == PreprocessingMethod.UNET:
            self.unet = UNetSegmenter(unet_model_path)
        elif method == PreprocessingMethod.YOLO:
            self.yolo = YOLODetector(yolo_model_path)
        
        logger.info(f"AIPreprocessor initialized with method: {method.value}")
    
    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Preprocess image using selected AI method
        
        Returns:
            Tuple of (processed_image, processing_info)
        """
        info = {
            'method': self.method.value,
            'original_shape': image.shape,
            'success': False
        }
        
        try:
            if self.method == PreprocessingMethod.UNET:
                return self._process_with_unet(image, info)
            elif self.method == PreprocessingMethod.YOLO:
                return self._process_with_yolo(image, info)
            else:  # Fallback to Otsu
                return self._process_with_otsu(image, info)
                
        except Exception as e:
            logger.error(f"AI preprocessing failed: {e}")
            # Fallback to traditional method
            return self._process_with_otsu(image, info)

    def _process_with_unet(self, image: np.ndarray, info: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process image using U-Net segmentation"""
        mask = self.unet.segment_skull(image)

        if mask is None:
            logger.warning("U-Net segmentation failed, falling back to Otsu")
            return self._process_with_otsu(image, info)

        # Apply mask to image
        if len(image.shape) == 3:
            masked_image = image.copy()
            masked_image[mask == 0] = [0, 0, 0]  # Set background to black
        else:
            masked_image = image * mask

        # Find bounding box of segmented region
        coords = np.where(mask > 0)
        if len(coords[0]) == 0:
            logger.warning("No skull region found in segmentation")
            return self._process_with_otsu(image, info)

        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()

        # Crop to bounding box
        cropped = masked_image[y_min:y_max+1, x_min:x_max+1]

        # Resize and finalize
        processed = self._finalize_processing(cropped)

        info.update({
            'success': True,
            'bbox': (x_min, y_min, x_max, y_max),
            'mask_pixels': np.sum(mask),
            'final_shape': processed.shape
        })

        return processed, info

    def _process_with_yolo(self, image: np.ndarray, info: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process image using YOLO detection"""
        bbox = self.yolo.detect_skull(image)

        if bbox is None:
            logger.warning("YOLO detection failed, falling back to Otsu")
            return self._process_with_otsu(image, info)

        x1, y1, x2, y2 = bbox

        # Crop to detected bounding box
        cropped = image[y1:y2, x1:x2]

        # Apply additional processing to remove background within bbox
        if len(cropped.shape) == 3:
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        else:
            gray = cropped.copy()

        # Use Otsu within the detected region for refinement
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find largest contour (skull)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(gray)
            cv2.fillPoly(mask, [largest_contour], 255)

            # Apply refined mask
            if len(cropped.shape) == 3:
                refined = cropped.copy()
                refined[mask == 0] = [0, 0, 0]
            else:
                refined = cropped * (mask // 255)
        else:
            refined = cropped

        # Resize and finalize
        processed = self._finalize_processing(refined)

        info.update({
            'success': True,
            'bbox': bbox,
            'confidence': getattr(self.yolo, 'last_confidence', 0.0),
            'final_shape': processed.shape
        })

        return processed, info

    def _process_with_otsu(self, image: np.ndarray, info: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Fallback traditional Otsu processing"""
        try:
            from .image_preprocessing import ImagePreprocessor
        except ImportError:
            from image_preprocessing import ImagePreprocessor

        traditional_processor = ImagePreprocessor(final_size=self.target_size[0])
        processed, otsu_info = traditional_processor.preprocess_image(image)

        info.update({
            'success': True,
            'fallback_method': 'otsu',
            **otsu_info
        })

        return processed, info

    def _finalize_processing(self, image: np.ndarray) -> np.ndarray:
        """Apply final processing steps"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Ensure non-zero size
        if gray.shape[0] == 0 or gray.shape[1] == 0:
            gray = np.ones((64, 64), dtype=np.uint8) * 128

        # Make square with padding
        h, w = gray.shape
        max_dim = max(h, w)

        # Create square canvas
        square = np.zeros((max_dim, max_dim), dtype=gray.dtype)

        # Center the image
        start_h = (max_dim - h) // 2
        start_w = (max_dim - w) // 2
        square[start_h:start_h + h, start_w:start_w + w] = gray

        # Resize to target size
        resized = cv2.resize(square, (256, 256), interpolation=cv2.INTER_AREA)

        # Center crop to final target size
        crop_size = self.target_size[0]
        start = (256 - crop_size) // 2
        cropped = resized[start:start + crop_size, start:start + crop_size]

        # Apply light Gaussian blur
        blurred = cv2.GaussianBlur(cropped, (3, 3), 0.6)

        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)

        return enhanced
