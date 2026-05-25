"""
Abstract Base Class for Decision Algorithms.

All decision algorithms must implement this interface to be
usable by the DecisionModule orchestrator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class BaseDecisionAlgorithm(ABC):
    """
    Strategy interface for quality-assignment decision algorithms.

    Implementations predict the optimal compression quality for each
    region (ROI / RONI) given its visual features and the estimated
    original quality from ImageMagick.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    # ── Required ────────────────────────────────────────────────────

    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """Load a pre-trained model from disk."""

    @abstractmethod
    def predict_quality(
        self,
        region: Dict[str, Any],
        detection_metadata: Dict[str, Any],
        max_quality_cap: Optional[int] = None,
    ) -> int:
        """
        Predict the compression quality for a single region.

        Args:
            region: ROI region dict from detection output.
            detection_metadata: Global detection metadata dict.
            max_quality_cap: Never exceed this quality (ImageMagick estimate).

        Returns:
            Quality integer in [min_quality, max_quality].
        """

    @abstractmethod
    def is_trained(self) -> bool:
        """Return True if a trained model is loaded."""

    # ── Feature Extraction ──────────────────────────────────────────

    def extract_features(
        self,
        region: Dict[str, Any],
        detection_metadata: Dict[str, Any],
    ) -> np.ndarray:
        """
        Extract a numeric feature vector from a region dict.
        Shared across decision algorithms unless overridden.
        """
        features = [
            region.get("importance_score", 0.0),
            region.get("area_percentage", 0.0),
            region.get("edge_complexity", 0.0),
            region.get("color_variance", 0.0),
            len(region.get("detected_objects", [])),
        ]

        objects = region.get("detected_objects", [])
        avg_conf = float(np.mean([o["confidence"] for o in objects])) if objects else 0.0
        features.append(avg_conf)

        is_bg = 1.0 if region.get("region_type") == "background" else 0.0
        features.append(is_bg)

        rt_map = {"object": 0, "quadtree_cell": 1, "background": 2, "foreground": 0}
        features.append(float(rt_map.get(region.get("region_type", "object"), 0)))

        return np.array(features, dtype=np.float32)

    # ── Info ────────────────────────────────────────────────────────

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the loaded model."""

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        """
        Return parameter descriptors for the DevGUI.
        """
        return []
