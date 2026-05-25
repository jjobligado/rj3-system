"""
Input Module for Modular ROI Image Compression System

This module handles image input, validation, format conversion, and standardization
for downstream processing. Supports JPG, PNG, and HEIC formats.

Author: ROI Compression System
Version: 1.0.0
"""

import io
import os
from typing import Dict, Any, Tuple, Optional, Union
from pathlib import Path
from enum import Enum
import numpy as np
from PIL import Image
import pillow_heif
from dataclasses import dataclass, asdict
import hashlib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageFormat(Enum):
    """Supported input image formats"""
    JPG = "jpg"
    JPEG = "jpeg"
    PNG = "png"
    HEIC = "heic"
    HEIF = "heif"


class ProcessingMode(Enum):
    """Processing environment modes"""
    SERVER = "server"
    CLIENT = "client"


@dataclass
class ImageMetadata:
    """Standardized image metadata"""
    width: int
    height: int
    channels: int
    original_format: str
    file_size_bytes: int
    color_mode: str
    has_alpha: bool
    dpi: Tuple[int, int]
    image_hash: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary"""
        return asdict(self)


@dataclass
class StandardizedImage:
    """Standardized image output container"""
    image_array: np.ndarray
    metadata: ImageMetadata
    processing_mode: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable format (excluding image array)"""
        return {
            "metadata": self.metadata.to_dict(),
            "processing_mode": self.processing_mode,
            "array_shape": self.image_array.shape,
            "array_dtype": str(self.image_array.dtype)
        }
    
    def to_detection_input(self) -> Dict[str, Any]:
        """
        Prepare standardized format for Detection Module input
        
        Returns:
            Dictionary ready for Detection Module's detect() method
        """
        return {
            "image_array": self.image_array,
            "metadata": self.metadata.to_dict(),
            "processing_mode": self.processing_mode
        }


class InputModule:
    """
    Input Module for image preprocessing and standardization
    
    Features:
    - Multi-format support (JPG, PNG, HEIC)
    - Server-side and client-side deployment
    - Image validation and error handling
    - Standardized output format (RGB numpy array)
    - Metadata extraction and preservation
    """
    
    SUPPORTED_FORMATS = {fmt.value for fmt in ImageFormat}
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB default
    MIN_DIMENSION = 32
    MAX_DIMENSION = 8192
    
    def __init__(self, 
                 mode: ProcessingMode = ProcessingMode.SERVER,
                 max_file_size: int = MAX_FILE_SIZE,
                 auto_orient: bool = True):
        """
        Initialize Input Module
        
        Args:
            mode: Processing mode (server or client)
            max_file_size: Maximum allowed file size in bytes
            auto_orient: Automatically orient images based on EXIF
        """
        self.mode = mode
        self.max_file_size = max_file_size
        self.auto_orient = auto_orient
        
        # Override limits from frontend config if available
        self._load_resolution_config()
        
        # Register HEIF opener
        pillow_heif.register_heif_opener()
        
        logger.info(f"InputModule initialized in {mode.value} mode")
    
    def _load_resolution_config(self):
        """Load resolution limits from frontend_config.yaml if available."""
        try:
            config_path = Path(__file__).parent.parent / "config" / "frontend_config.yaml"
            if config_path.exists():
                import yaml
                with config_path.open("r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                if "min_image_dimension" in cfg:
                    self.MIN_DIMENSION = int(cfg["min_image_dimension"])
                if "max_image_dimension" in cfg:
                    self.MAX_DIMENSION = int(cfg["max_image_dimension"])
                if "max_file_size_mb" in cfg:
                    self.max_file_size = int(cfg["max_file_size_mb"]) * 1024 * 1024
        except Exception:
            pass  # Use defaults if config is unavailable
    
    def validate_image(self, image_data: Union[bytes, str, Path]) -> Tuple[bool, Optional[str]]:
        """
        Validate image before processing
        
        Args:
            image_data: Image file path or bytes
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            # Check file size
            if isinstance(image_data, bytes):
                size = len(image_data)
            else:
                size = os.path.getsize(image_data)
            
            if size > self.max_file_size:
                return False, f"File size ({size} bytes) exceeds maximum ({self.max_file_size} bytes)"
            
            if size == 0:
                return False, "Empty file"
            
            # Try to open and validate image
            img = self._load_image(image_data)
            
            # Check dimensions
            width, height = img.size
            if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
                return False, f"Image too small (minimum {self.MIN_DIMENSION}x{self.MIN_DIMENSION})"
            
            if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
                return False, f"Image too large (maximum {self.MAX_DIMENSION}x{self.MAX_DIMENSION})"
            
            return True, None
            
        except Exception as e:
            return False, f"Validation error: {str(e)}"
    
    def _load_image(self, image_data: Union[bytes, str, Path]) -> Image.Image:
        """
        Load image from various sources
        
        Args:
            image_data: Image file path or bytes
            
        Returns:
            PIL Image object
        """
        if isinstance(image_data, bytes):
            img = Image.open(io.BytesIO(image_data))
        else:
            img = Image.open(image_data)
        
        return img
    
    def _extract_metadata(self, 
                          img: Image.Image, 
                          original_format: str,
                          file_size: int) -> ImageMetadata:
        """
        Extract comprehensive metadata from image
        
        Args:
            img: PIL Image object
            original_format: Original file format
            file_size: Original file size in bytes
            
        Returns:
            ImageMetadata object
        """
        width, height = img.size
        mode = img.mode
        
        # Determine number of channels
        if mode == 'RGB':
            channels = 3
            has_alpha = False
        elif mode == 'RGBA':
            channels = 4
            has_alpha = True
        elif mode == 'L':
            channels = 1
            has_alpha = False
        elif mode == 'LA':
            channels = 2
            has_alpha = True
        else:
            channels = len(mode)
            has_alpha = 'A' in mode
        
        # Get DPI
        dpi = img.info.get('dpi', (72, 72))
        if not isinstance(dpi, tuple):
            dpi = (72, 72)
        
        # Calculate image hash for deduplication
        img_array = np.array(img)
        image_hash = hashlib.md5(img_array.tobytes()).hexdigest()
        
        return ImageMetadata(
            width=width,
            height=height,
            channels=channels,
            original_format=original_format.lower(),
            file_size_bytes=file_size,
            color_mode=mode,
            has_alpha=has_alpha,
            dpi=dpi,
            image_hash=image_hash
        )
    
    def _convert_to_rgb(self, img: Image.Image) -> np.ndarray:
        """
        Convert image to standardized RGB numpy array
        
        Args:
            img: PIL Image object
            
        Returns:
            RGB numpy array (H, W, 3) with uint8 dtype
        """
        # Apply auto-orientation if enabled
        if self.auto_orient:
            try:
                img = self._auto_orient(img)
            except Exception as e:
                logger.warning(f"Auto-orientation failed: {e}")
        
        # Convert to RGB
        if img.mode != 'RGB':
            if img.mode == 'RGBA':
                # Handle transparency by compositing on white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            else:
                img = img.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.uint8)
        
        # Ensure 3D array (H, W, 3)
        if len(img_array.shape) == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        
        return img_array
    
    def _auto_orient(self, img: Image.Image) -> Image.Image:
        """
        Auto-orient image based on EXIF orientation tag
        
        Args:
            img: PIL Image object
            
        Returns:
            Oriented PIL Image
        """
        try:
            exif = img._getexif()
            if exif is not None:
                orientation = exif.get(0x0112)  # Orientation tag
                if orientation:
                    if orientation == 3:
                        img = img.rotate(180, expand=True)
                    elif orientation == 6:
                        img = img.rotate(270, expand=True)
                    elif orientation == 8:
                        img = img.rotate(90, expand=True)
        except (AttributeError, KeyError, IndexError):
            pass
        
        return img
    
    def process(self, 
                image_data: Union[bytes, str, Path],
                format_hint: Optional[str] = None) -> StandardizedImage:
        """
        Main processing function - converts input image to standardized format
        
        Args:
            image_data: Image file path or bytes
            format_hint: Optional format hint (e.g., 'jpg', 'png', 'heic')
            
        Returns:
            StandardizedImage object containing RGB array and metadata
            
        Raises:
            ValueError: If image validation fails
            IOError: If image cannot be loaded
        """
        # Validate image
        is_valid, error_msg = self.validate_image(image_data)
        if not is_valid:
            raise ValueError(f"Image validation failed: {error_msg}")
        
        # Determine file size
        if isinstance(image_data, bytes):
            file_size = len(image_data)
        else:
            file_size = os.path.getsize(image_data)
        
        # Load image
        try:
            img = self._load_image(image_data)
        except Exception as e:
            raise IOError(f"Failed to load image: {str(e)}")
        
        # Determine format
        if format_hint:
            original_format = format_hint.lower()
        else:
            original_format = img.format.lower() if img.format else 'unknown'
        
        # Extract metadata
        metadata = self._extract_metadata(img, original_format, file_size)
        
        # Convert to standardized RGB array
        img_array = self._convert_to_rgb(img)
        
        # Create standardized output
        standardized = StandardizedImage(
            image_array=img_array,
            metadata=metadata,
            processing_mode=self.mode.value
        )
        
        logger.info(f"Processed image: {metadata.width}x{metadata.height}, "
                   f"format={metadata.original_format}, size={metadata.file_size_bytes} bytes")
        
        return standardized
    
    def process_batch(self, 
                      image_data_list: list) -> list:
        """
        Process multiple images in batch
        
        Args:
            image_data_list: List of image paths or bytes
            
        Returns:
            List of StandardizedImage objects
        """
        results = []
        errors = []
        
        for idx, image_data in enumerate(image_data_list):
            try:
                result = self.process(image_data)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process image {idx}: {str(e)}")
                errors.append((idx, str(e)))
        
        if errors:
            logger.warning(f"Batch processing completed with {len(errors)} errors")
        
        return results
    
    @staticmethod
    def get_format_from_path(file_path: Union[str, Path]) -> str:
        """
        Extract format from file path
        
        Args:
            file_path: Path to image file
            
        Returns:
            Format string (e.g., 'jpg', 'png')
        """
        ext = Path(file_path).suffix.lower().lstrip('.')
        return ext if ext in InputModule.SUPPORTED_FORMATS else 'unknown'


# Convenience function for quick processing
def process_image(image_data: Union[bytes, str, Path], 
                  mode: str = "server") -> StandardizedImage:
    """
    Convenience function to quickly process an image
    
    Args:
        image_data: Image file path or bytes
        mode: Processing mode ('server' or 'client')
        
    Returns:
        StandardizedImage object
    """
    input_module = InputModule(mode=ProcessingMode(mode))
    return input_module.process(image_data)


if __name__ == "__main__":
    # Example usage
    print("Input Module - Example Usage")
    print("-" * 50)
    
    # This would work with actual image files
    # module = InputModule(mode=ProcessingMode.SERVER)
    # result = module.process("example.jpg")
    # print(f"Processed image shape: {result.image_array.shape}")
    # print(f"Metadata: {result.metadata.to_dict()}")
