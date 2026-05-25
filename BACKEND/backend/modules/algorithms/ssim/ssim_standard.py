"""
Standard SSIM Algorithm — Concrete Strategy

Extracted from the original CompressionModule.  Uses PyTorch for
GPU-accelerated computation with scikit-image CPU fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import cv2
import numpy as np

from .base import BaseSSIMAlgorithm

logger = logging.getLogger(__name__)

# Lazy imports — same pattern as original compression_module.py
try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
    TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    TORCH_CUDA = False

try:
    from skimage.metrics import structural_similarity as skimage_ssim

    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


class StandardSSIM(BaseSSIMAlgorithm):
    """Wang et al. standard SSIM with PyTorch GPU acceleration."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)

    def compute(self, original: np.ndarray, compressed: np.ndarray) -> float:
        # Convert to grayscale
        if len(original.shape) == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            compressed_gray = cv2.cvtColor(compressed, cv2.COLOR_BGR2GRAY)
        else:
            original_gray = original
            compressed_gray = compressed

        overall_ssim = 0.0

        try:
            if TORCH_AVAILABLE:
                device = torch.device("cuda" if TORCH_CUDA else "cpu")
                overall_ssim = self._pytorch_ssim(
                    original_gray, compressed_gray, device
                )
                backend = "GPU (CUDA)" if TORCH_CUDA else "CPU (PyTorch)"
                logger.info(f"[SSIM] via PyTorch {backend}: {overall_ssim:.6f}")
            elif SKIMAGE_AVAILABLE:
                overall_ssim = skimage_ssim(
                    original_gray,
                    compressed_gray,
                    data_range=self.config.get("ssim_data_range", 255),
                )
                logger.info(f"[SSIM] via scikit-image (CPU): {overall_ssim:.6f}")
            else:
                logger.warning("[SSIM] No backend available — returning 0.0")
        except Exception as e:
            logger.warning(f"[SSIM] PyTorch failed ({e}), falling back to scikit-image")
            if SKIMAGE_AVAILABLE:
                overall_ssim = skimage_ssim(
                    original_gray,
                    compressed_gray,
                    data_range=self.config.get("ssim_data_range", 255),
                )

        return float(overall_ssim)

    def get_name(self) -> str:
        return "SSIM"

    # ── PyTorch SSIM (extracted from compression_module.py) ─────────

    @staticmethod
    def _pytorch_ssim(
        original_gray: np.ndarray,
        compressed_gray: np.ndarray,
        device: "torch.device",
        window_size: int = 11,
        C1: float = (0.01 * 255) ** 2,
        C2: float = (0.03 * 255) ** 2,
    ) -> float:
        img1 = (
            torch.from_numpy(original_gray.astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )
        img2 = (
            torch.from_numpy(compressed_gray.astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )

        sigma = 1.5
        coords = (
            torch.arange(window_size, dtype=torch.float32, device=device)
            - window_size // 2
        )
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = g.unsqueeze(1) * g.unsqueeze(0)
        window = window.unsqueeze(0).unsqueeze(0)

        pad = window_size // 2
        mu1 = F.conv2d(img1, window, padding=pad)
        mu2 = F.conv2d(img2, window, padding=pad)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 ** 2, window, padding=pad) - mu1_sq
        sigma2_sq = F.conv2d(img2 ** 2, window, padding=pad) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=pad) - mu1_mu2

        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim_map = numerator / denominator

        return float(ssim_map.mean().cpu().item())
