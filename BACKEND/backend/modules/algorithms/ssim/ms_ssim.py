"""
Multi-Scale SSIM (MS-SSIM) Algorithm — Concrete Strategy

Computes SSIM at multiple scales following Wang, Simoncelli & Bovik (2003).
Uses PyTorch for GPU acceleration with a pure-numpy CPU fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import cv2
import numpy as np

from .base import BaseSSIMAlgorithm

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
    TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    TORCH_CUDA = False

# Standard MS-SSIM weights from Wang et al. (5 scales)
MS_SSIM_WEIGHTS = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]


class MultiScaleSSIM(BaseSSIMAlgorithm):
    """Multi-Scale Structural Similarity (MS-SSIM)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.num_scales = config.get("ms_ssim_scales", 5)
        self.weights = MS_SSIM_WEIGHTS[: self.num_scales]
        # Re-normalize weights to sum to 1
        w_sum = sum(self.weights)
        self.weights = [w / w_sum for w in self.weights]

    def compute(self, original: np.ndarray, compressed: np.ndarray) -> float:
        # Convert to grayscale
        if len(original.shape) == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            compressed_gray = cv2.cvtColor(compressed, cv2.COLOR_BGR2GRAY)
        else:
            original_gray = original
            compressed_gray = compressed

        try:
            if TORCH_AVAILABLE:
                device = torch.device("cuda" if TORCH_CUDA else "cpu")
                score = self._pytorch_ms_ssim(
                    original_gray, compressed_gray, device
                )
                backend = "GPU (CUDA)" if TORCH_CUDA else "CPU (PyTorch)"
                logger.info(f"[MS-SSIM] via PyTorch {backend}: {score:.6f}")
                return float(score)
            else:
                score = self._numpy_ms_ssim(original_gray, compressed_gray)
                logger.info(f"[MS-SSIM] via NumPy (CPU): {score:.6f}")
                return float(score)
        except Exception as e:
            logger.warning(f"[MS-SSIM] PyTorch failed ({e}), falling back to NumPy CPU")
            try:
                score = self._numpy_ms_ssim(original_gray, compressed_gray)
                logger.info(f"[MS-SSIM] via NumPy fallback (CPU): {score:.6f}")
                return float(score)
            except Exception as e2:
                logger.warning(f"[MS-SSIM] NumPy fallback also failed ({e2}), returning 0.0")
                return 0.0

    def get_name(self) -> str:
        return "MS-SSIM"

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        return [
            {
                "name": "ms_ssim_scales",
                "type": "int",
                "default": 5,
                "label": "Number of scales",
                "min": 2,
                "max": 7,
            },
        ]

    # ── PyTorch Implementation ──────────────────────────────────────

    def _pytorch_ms_ssim(
        self,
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

        # Build Gaussian window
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

        ms_ssim_vals: List[float] = []
        cs_vals: List[float] = []

        for scale_idx in range(self.num_scales):
            # Check minimum size
            if img1.shape[2] < window_size or img1.shape[3] < window_size:
                break

            # Compute statistics
            mu1 = F.conv2d(img1, window, padding=pad)
            mu2 = F.conv2d(img2, window, padding=pad)
            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = F.conv2d(img1 ** 2, window, padding=pad) - mu1_sq
            sigma2_sq = F.conv2d(img2 ** 2, window, padding=pad) - mu2_sq
            sigma12 = F.conv2d(img1 * img2, window, padding=pad) - mu1_mu2

            # Luminance and contrast-structure
            luminance = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
            cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

            cs_vals.append(float(cs.mean().cpu().item()))

            if scale_idx == self.num_scales - 1:
                # Last scale: include luminance
                ssim_val = float((luminance * cs).mean().cpu().item())
                ms_ssim_vals.append(ssim_val)

            # Downsample for next scale
            img1 = F.avg_pool2d(img1, 2)
            img2 = F.avg_pool2d(img2, 2)

        # Combine across scales using weights
        if not cs_vals:
            return 0.0

        # MS-SSIM = product of (cs_j ^ weight_j) * (luminance_last ^ weight_last)
        result = 1.0
        for i, cs_v in enumerate(cs_vals):
            w = self.weights[i] if i < len(self.weights) else self.weights[-1]
            result *= max(cs_v, 1e-10) ** w

        return float(np.clip(result, 0.0, 1.0))

    # ── NumPy Fallback ──────────────────────────────────────────────

    def _numpy_ms_ssim(
        self,
        original_gray: np.ndarray,
        compressed_gray: np.ndarray,
        window_size: int = 11,
        C1: float = (0.01 * 255) ** 2,
        C2: float = (0.03 * 255) ** 2,
    ) -> float:
        img1 = original_gray.astype(np.float64)
        img2 = compressed_gray.astype(np.float64)

        cs_vals: List[float] = []

        for scale_idx in range(self.num_scales):
            if min(img1.shape) < window_size:
                break

            mu1 = cv2.GaussianBlur(img1, (window_size, window_size), 1.5)
            mu2 = cv2.GaussianBlur(img2, (window_size, window_size), 1.5)

            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = (
                cv2.GaussianBlur(img1 ** 2, (window_size, window_size), 1.5) - mu1_sq
            )
            sigma2_sq = (
                cv2.GaussianBlur(img2 ** 2, (window_size, window_size), 1.5) - mu2_sq
            )
            sigma12 = (
                cv2.GaussianBlur(img1 * img2, (window_size, window_size), 1.5)
                - mu1_mu2
            )

            cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
            cs_vals.append(float(np.mean(cs)))

            # Downsample
            img1 = cv2.resize(
                img1,
                (img1.shape[1] // 2, img1.shape[0] // 2),
                interpolation=cv2.INTER_AREA,
            )
            img2 = cv2.resize(
                img2,
                (img2.shape[1] // 2, img2.shape[0] // 2),
                interpolation=cv2.INTER_AREA,
            )

        if not cs_vals:
            return 0.0

        result = 1.0
        for i, cs_v in enumerate(cs_vals):
            w = self.weights[i] if i < len(self.weights) else self.weights[-1]
            result *= max(cs_v, 1e-10) ** w

        return float(np.clip(result, 0.0, 1.0))
