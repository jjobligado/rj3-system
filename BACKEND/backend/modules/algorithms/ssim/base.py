"""
Abstract Base Class for SSIM Algorithms.

All SSIM/quality-metric algorithms must implement this interface
to be usable by the CompressionModule orchestrator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np


class BaseSSIMAlgorithm(ABC):
    """
    Strategy interface for image quality metric computation.

    Implementations compute a scalar similarity score [0, 1] between
    an original and compressed image.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def compute(
        self,
        original: np.ndarray,
        compressed: np.ndarray,
    ) -> float:
        """
        Compute similarity between original and compressed images (BGR).

        Args:
            original:   Original image as BGR uint8 numpy array.
            compressed: Compressed image as BGR uint8 numpy array.

        Returns:
            Similarity score in [0.0, 1.0].
        """

    @abstractmethod
    def get_name(self) -> str:
        """Human-readable name for display (e.g. 'SSIM', 'MS-SSIM')."""

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        """Parameter descriptors for the DevGUI."""
        return []
