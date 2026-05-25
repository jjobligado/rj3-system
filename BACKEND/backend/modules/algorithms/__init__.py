"""
Algorithm Strategy Framework for the ROI Compression System.

Provides swappable algorithm implementations for:
- Segmentation (YOLOv11n, YOLOv8n, ...)
- Decision (MLP, Random Forest, ...)
- SSIM Preview (SSIM, MS-SSIM, ...)
"""

from .registry import AlgorithmRegistry, ALGORITHM_REGISTRY

__all__ = ["AlgorithmRegistry", "ALGORITHM_REGISTRY"]
