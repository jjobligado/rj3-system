"""
Algorithm Registry & Compatibility Checker

Central registry mapping algorithm names → classes for each pipeline stage.
Provides compatibility validation (e.g., QuadTree only works with YOLO-based
segmenters) and factory methods for instantiation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Algorithm Presets
# ──────────────────────────────────────────────────────────────────────

ALGORITHM_PRESETS = {
    "set_a": {
        "label": "Set A (Current)",
        "segmentation": "yolov11n",
        "decision": "mlp",
        "ssim": "ssim",
    },
    "set_b": {
        "label": "Set B",
        "segmentation": "yolov8n",
        "decision": "random_forest",
        "ssim": "ms_ssim",
    },
}


# ──────────────────────────────────────────────────────────────────────
# Compatibility Rules
# ──────────────────────────────────────────────────────────────────────

# Features that specific algorithms support
_ALGORITHM_CAPABILITIES: Dict[str, Dict[str, Dict[str, bool]]] = {
    "segmentation": {
        "yolov11n": {"supports_masks": True, "supports_quadtree": True, "is_yolo": True},
        "yolov8n":  {"supports_masks": True, "supports_quadtree": True, "is_yolo": True},
    },
    "decision": {
        "mlp":           {"supports_trained_model": True},
        "random_forest": {"supports_trained_model": True},
    },
    "ssim": {
        "ssim":    {"multiscale": False},
        "ms_ssim": {"multiscale": True},
    },
}


def get_algorithm_capabilities(stage: str, algorithm: str) -> Dict[str, bool]:
    """Return capability flags for a specific algorithm."""
    return _ALGORITHM_CAPABILITIES.get(stage, {}).get(algorithm, {})


def check_compatibility(
    segmentation: str,
    decision: str,
    ssim_algo: str,
    enable_quadtree: bool = False,
) -> List[str]:
    """
    Check for incompatible algorithm combinations.

    Returns a list of warning strings. Empty list means all compatible.
    """
    warnings: List[str] = []

    seg_caps = get_algorithm_capabilities("segmentation", segmentation)

    # QuadTree requires YOLO-based segmenter
    if enable_quadtree and not seg_caps.get("supports_quadtree", False):
        warnings.append(
            f"AIW-QS (QuadTree) is not compatible with '{segmentation}'. "
            f"QuadTree requires a YOLO-based segmentation algorithm."
        )

    return warnings


# ──────────────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────────────

class AlgorithmRegistry:
    """
    Central registry for algorithm implementations.

    Usage:
        registry = AlgorithmRegistry()
        registry.register("segmentation", "yolov11n", YOLOv11nSegmentation)
        algo_class = registry.get("segmentation", "yolov11n")
        instance = registry.create("segmentation", "yolov11n", config={...})
    """

    def __init__(self) -> None:
        # stage → {name → class}
        self._registry: Dict[str, Dict[str, Type]] = {
            "segmentation": {},
            "decision": {},
            "ssim": {},
        }

    def register(self, stage: str, name: str, cls: Type) -> None:
        """Register an algorithm class for a pipeline stage."""
        if stage not in self._registry:
            raise ValueError(f"Unknown stage '{stage}'. Valid: {list(self._registry)}")
        self._registry[stage][name] = cls
        logger.info(f"Registered algorithm: {stage}/{name} → {cls.__name__}")

    def get(self, stage: str, name: str) -> Type:
        """Get algorithm class by stage and name."""
        if stage not in self._registry:
            raise ValueError(f"Unknown stage '{stage}'.")
        if name not in self._registry[stage]:
            available = list(self._registry[stage].keys())
            raise ValueError(
                f"Algorithm '{name}' not found for stage '{stage}'. "
                f"Available: {available}"
            )
        return self._registry[stage][name]

    def create(self, stage: str, name: str, config: Optional[Dict[str, Any]] = None) -> Any:
        """Instantiate an algorithm by stage and name."""
        cls = self.get(stage, name)
        return cls(config or {})

    def list_algorithms(self, stage: str) -> List[str]:
        """List all registered algorithm names for a stage."""
        if stage not in self._registry:
            return []
        return list(self._registry[stage].keys())

    def list_all(self) -> Dict[str, List[str]]:
        """List all registered algorithms grouped by stage."""
        return {stage: list(algos.keys()) for stage, algos in self._registry.items()}

    def get_compatible_settings(self, stage: str, name: str) -> List[Dict[str, Any]]:
        """Get tunable parameter metadata for a specific algorithm (for DevGUI)."""
        cls = self.get(stage, name)
        if hasattr(cls, "get_tunable_parameters"):
            return cls.get_tunable_parameters()
        return []


# ──────────────────────────────────────────────────────────────────────
# Global singleton (populated by algorithm modules on import)
# ──────────────────────────────────────────────────────────────────────

ALGORITHM_REGISTRY = AlgorithmRegistry()
