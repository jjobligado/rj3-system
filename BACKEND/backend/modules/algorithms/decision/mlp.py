"""
MLP Decision Algorithm — Concrete Strategy

Extracted from the original DecisionModule.  Uses a PyTorch
Multi-Layer Perceptron to predict per-region compression quality.
Falls back to heuristic defaults when no trained model is available.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .base import BaseDecisionAlgorithm

logger = logging.getLogger(__name__)


# ── PyTorch model architecture ──────────────────────────────────────

class DecisionMLP(nn.Module):
    """Small feed-forward network: features → quality score."""

    def __init__(self, input_size: int = 8) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ── Strategy Implementation ─────────────────────────────────────────

class MLPDecisionAlgorithm(BaseDecisionAlgorithm):
    """MLP-based decision algorithm for compression quality prediction."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[DecisionMLP] = None
        self._is_trained = False

        model_path = config.get("mlp_model_path") or config.get("model_path")
        if model_path:
            self.load_model(model_path)

    # ── Model Loading ───────────────────────────────────────────────

    def load_model(self, model_path: str) -> None:
        try:
            path_obj = Path(model_path)
            if not path_obj.exists():
                logger.warning(
                    f"MLP model not found at {model_path}. Using heuristic defaults."
                )
                return

            logger.info(f"[MLP] Loading PyTorch model from {model_path}")
            self.model = DecisionMLP().to(self.device)
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)

            # Handle key mismatch: if the saved state_dict has bare keys
            # (e.g. "0.weight") instead of "network.0.weight", remap them.
            sample_key = next(iter(state_dict), "")
            if sample_key and not sample_key.startswith("network."):
                state_dict = {f"network.{k}": v for k, v in state_dict.items()}
                logger.info("[MLP] Remapped bare state_dict keys to 'network.*'")

            self.model.load_state_dict(state_dict)
            self.model.eval()
            self._is_trained = True
            logger.info("[MLP] Model loaded successfully")
        except Exception as e:
            logger.error(f"[MLP] Failed to load model: {e}")
            self._is_trained = False

    # ── Prediction ──────────────────────────────────────────────────

    def predict_quality(
        self,
        region: Dict[str, Any],
        detection_metadata: Dict[str, Any],
        max_quality_cap: Optional[int] = None,
    ) -> int:
        """Predict compression quality using percentage-based reduction of ImageMagick estimate.

        Always applies deterministic rules:
          - ROI:  retain 90% of estimated quality (deduct 10%)
          - RONI: retain 70% of estimated quality (deduct 30%)

        The trained MLP model is kept loaded for reference / future research,
        but auto quality always follows the percentage-based rule to guarantee
        consistent results aligned with ImageMagick estimation.
        """
        import math

        is_bg = region.get("region_type") == "background"
        est_q = max_quality_cap if max_quality_cap is not None else 85

        if is_bg:
            raw = est_q * 0.7   # Retain 70% for RONI (deduct 30%)
        else:
            raw = est_q * 0.9   # Retain 90% for ROI  (deduct 10%)

        if raw < 1:
            quality = max(1, math.ceil(raw))
        else:
            quality = max(1, math.floor(raw))

        # Never exceed ImageMagick estimated quality
        if max_quality_cap is not None:
            quality = min(quality, max_quality_cap)

        region_type = "RONI" if is_bg else "ROI"
        logger.info(
            f"[MLP] {region_type} quality: {quality} "
            f"({'70%' if is_bg else '90%'} of estimated {est_q})"
        )

        return quality

    # ── Status ──────────────────────────────────────────────────────

    def is_trained(self) -> bool:
        return self._is_trained

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": "MLP (PyTorch)",
            "trained": self._is_trained,
            "path": self.config.get("mlp_model_path", "models/decision_mlp.pth"),
            "device": str(self.device),
        }

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        return [
            {
                "name": "mlp_model_path",
                "type": "str",
                "default": "models/decision_mlp.pth",
                "label": "MLP model path",
            },
        ]
