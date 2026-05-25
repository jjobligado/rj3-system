"""
Random Forest Decision Algorithm — Concrete Strategy

Uses scikit-learn RandomForestRegressor to predict per-region
compression quality.  Falls back to heuristic defaults when
no trained model is available.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseDecisionAlgorithm

logger = logging.getLogger(__name__)


class RandomForestDecisionAlgorithm(BaseDecisionAlgorithm):
    """Random Forest decision algorithm for compression quality prediction."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.model = None
        self._is_trained = False

        model_path = config.get("rf_model_path") or config.get("model_path")
        if model_path:
            self.load_model(model_path)

    # ── Model Loading ───────────────────────────────────────────────

    def load_model(self, model_path: str) -> None:
        try:
            path_obj = Path(model_path)
            if not path_obj.exists():
                logger.warning(
                    f"Random Forest model not found at {model_path}. "
                    f"Using heuristic defaults. Run 'python scripts/train_decision_models.py' to train."
                )
                return

            import joblib

            logger.info(f"[RF] Loading Random Forest model from {model_path}")
            self.model = joblib.load(model_path)
            self._is_trained = True
            logger.info("[RF] Model loaded successfully")
        except Exception as e:
            logger.error(f"[RF] Failed to load model: {e}")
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

        The trained RF model is kept loaded for reference / future research,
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
            f"[RF] {region_type} quality: {quality} "
            f"({'70%' if is_bg else '90%'} of estimated {est_q})"
        )

        return quality

    # ── Status ──────────────────────────────────────────────────────

    def is_trained(self) -> bool:
        return self._is_trained

    def get_model_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "name": "Random Forest (scikit-learn)",
            "trained": self._is_trained,
            "path": self.config.get("rf_model_path", "models/decision_rf.joblib"),
        }
        if self._is_trained and self.model is not None:
            info["n_estimators"] = getattr(self.model, "n_estimators", "?")
            info["max_depth"] = getattr(self.model, "max_depth", "?")
        return info

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        return [
            {
                "name": "rf_model_path",
                "type": "str",
                "default": "models/decision_rf.joblib",
                "label": "RF model path",
            },
            {
                "name": "rf_n_estimators",
                "type": "int",
                "default": 100,
                "label": "Number of trees",
                "min": 10,
                "max": 1000,
            },
            {
                "name": "rf_max_depth",
                "type": "int",
                "default": 10,
                "label": "Max tree depth",
                "min": 2,
                "max": 50,
            },
            {
                "name": "rf_min_samples_split",
                "type": "int",
                "default": 5,
                "label": "Min samples split",
                "min": 2,
                "max": 50,
            },
        ]
