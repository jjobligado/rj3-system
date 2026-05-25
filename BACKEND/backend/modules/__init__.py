"""
ROI-based Adaptive Image Compression System - Modules Package

4-Module Pipeline:
1. InputModule: Image input, validation, and standardization (ImageMagick)
2. DetectionModule: Object detection and ROI segmentation (orchestrator → swappable algorithm)
3. DecisionModule: Quality assignment per-region (orchestrator → swappable algorithm)
4. CompressionModule: Region-based adaptive compression with SSIM evaluation (orchestrator → swappable SSIM)

Algorithm Registry:
- Segmentation: YOLOv11n, YOLOv8n, (extensible)
- Decision: MLP, Random Forest, (extensible)
- SSIM: Standard SSIM, MS-SSIM, (extensible)

Author: ROI Compression System
Version: 2.0.0
"""

from .input_module import (
    InputModule,
    ImageFormat,
    ProcessingMode,
    ImageMetadata,
    StandardizedImage,
    process_image
)

from .detection_module import (
    DetectionModule,
    AdaptiveQuadtreeSegmentation,
    DetectedObject,
    ROIRegion,
    BoundingBox,
    DetectionOutput,
    validate_input
)

from .decision_module import (
    DecisionModule,
    CompressionParameters,
    CodecSelection,
    DecisionOutput,
    validate_decision_output
)

from .compression_module import (
    CompressionModule,
    CompressionResult,
    SSIMMetrics,
    PreviewData
)

from .imagemagick_utils import (
    estimate_quality,
    estimate_quality_from_array,
    compute_ssim,
    compute_ssim_from_arrays,
    get_imagemagick_version,
)

# Algorithm framework
from .algorithms.registry import (
    AlgorithmRegistry,
    ALGORITHM_REGISTRY,
    ALGORITHM_PRESETS,
    check_compatibility,
    get_algorithm_capabilities,
)

__version__ = "2.0.0"
__author__ = "ROI Compression System Team"

# Module metadata
MODULES = {
    'input': {
        'name': 'Input Module',
        'class': InputModule,
        'deployment': ['server', 'client'],
        'description': 'Image input, validation, and standardization (ImageMagick)'
    },
    'detection': {
        'name': 'Detection/Segmentation Module',
        'class': DetectionModule,
        'deployment': ['server'],
        'description': 'Object detection and ROI segmentation (swappable algorithm)'
    },
    'decision': {
        'name': 'Decision Module',
        'class': DecisionModule,
        'deployment': ['server'],
        'description': 'Quality assignment per-region (swappable algorithm)'
    },
    'compression': {
        'name': 'Compression/Preview Module',
        'class': CompressionModule,
        'deployment': ['server', 'client'],
        'description': 'Region-based adaptive compression with swappable SSIM evaluation'
    }
}

# Supported formats
SUPPORTED_IMAGE_FORMATS = ['jpg', 'jpeg', 'png', 'heic', 'heif']
SUPPORTED_CODECS = ['jpeg', 'webp', 'png', 'heic']

# Default configurations
DEFAULT_CONFIG = {
    'input': {
        'max_file_size': 50 * 1024 * 1024,
        'auto_orient': True,
        'mode': 'server'
    },
    'detection': {
        'segmentation_algorithm': 'yolov11n',
        'model_path': 'models/yolov11n-seg.pt',
        'confidence_threshold': 0.25,
        'iou_threshold': 0.45,
        'enable_aiw_qs': False
    },
    'decision': {
        'decision_algorithm': 'mlp',
        'mlp_model_path': 'models/decision_mlp.pth',
        'rf_model_path': 'models/decision_rf.joblib',
        'target_file_size_ratio': 0.5,
        'target_average_ssim': 0.85,
        'enable_variable_quality': True
    },
    'compression': {
        'ssim_algorithm': 'ssim',
        'enable_preview': True,
        'enable_fat_tbp': False,
        'auto_cleanup': True
    }
}


def get_module_info(module_name: str = None):
    if module_name:
        return MODULES.get(module_name.lower())
    return MODULES


def validate_system_requirements():
    missing = []
    required = [
        'numpy', 'cv2', 'PIL', 'yaml',
        'ultralytics', 'skimage', 'scipy', 'pillow_heif'
    ]
    for package in required:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'skimage':
                from skimage.metrics import structural_similarity
            else:
                __import__(package)
        except ImportError:
            missing.append(package)
    return len(missing) == 0, missing


def get_system_status():
    success, missing = validate_system_requirements()
    return {
        'version': __version__,
        'modules': list(MODULES.keys()),
        'dependencies_satisfied': success,
        'missing_dependencies': missing,
        'supported_formats': SUPPORTED_IMAGE_FORMATS,
        'supported_codecs': SUPPORTED_CODECS,
        'available_algorithms': ALGORITHM_REGISTRY.list_all(),
    }


__all__ = [
    # Input Module
    'InputModule', 'ImageFormat', 'ProcessingMode',
    'ImageMetadata', 'StandardizedImage', 'process_image',

    # Detection Module
    'DetectionModule', 'AdaptiveQuadtreeSegmentation',
    'DetectedObject', 'ROIRegion', 'BoundingBox', 'DetectionOutput',

    # Decision Module
    'DecisionModule', 'CompressionParameters',
    'CodecSelection', 'DecisionOutput',

    # Compression Module
    'CompressionModule', 'CompressionResult', 'SSIMMetrics', 'PreviewData',

    # Algorithm Registry
    'AlgorithmRegistry', 'ALGORITHM_REGISTRY', 'ALGORITHM_PRESETS',
    'check_compatibility', 'get_algorithm_capabilities',

    # Utility functions
    'get_module_info', 'validate_system_requirements', 'get_system_status',

    # ImageMagick utilities
    'estimate_quality', 'estimate_quality_from_array',
    'compute_ssim', 'compute_ssim_from_arrays', 'get_imagemagick_version',

    # Constants
    'MODULES', 'SUPPORTED_IMAGE_FORMATS', 'SUPPORTED_CODECS', 'DEFAULT_CONFIG',
]