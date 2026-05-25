"""
Abstract Base Class for Segmentation Algorithms.

All segmentation algorithms must implement this interface to be
usable by the DetectionModule orchestrator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseSegmentationAlgorithm(ABC):
    """
    Strategy interface for segmentation/detection algorithms.

    Each implementation must accept a config dict in __init__ and
    implement the methods below.  The DetectionModule delegates to
    whichever concrete class is selected in the config.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    # ── Required ────────────────────────────────────────────────────

    @abstractmethod
    def load_model(self) -> None:
        """Load / download the model weights."""

    @abstractmethod
    def detect(self, input_data: Dict[str, Any]) -> Any:
        """
        Run detection on standardized input.

        Args:
            input_data: Dict with 'image_array', 'metadata', 'processing_mode'.

        Returns:
            DetectionOutput dataclass (defined in detection_module.py).
        """

    # ── Capability Queries ──────────────────────────────────────────

    @abstractmethod
    def supports_masks(self) -> bool:
        """Return True if this algorithm produces per-object binary masks."""

    @abstractmethod
    def supports_quadtree(self) -> bool:
        """Return True if AIW-QS can be applied on top of this algorithm."""

    # ── Info ────────────────────────────────────────────────────────

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the loaded model (name, path, etc.)."""

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        """
        Return a list of parameter descriptors for the DevGUI.

        Each entry: {"name": str, "type": "float"|"int"|"bool",
                     "default": Any, "label": str, "min": ..., "max": ...}
        """
        return []
