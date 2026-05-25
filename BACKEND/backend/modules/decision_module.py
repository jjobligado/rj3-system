"""
Decision Module for ROI-based Image Compression System

Module 3 in the 4-module pipeline (Input → Detection → Decision → Compression).

This module is an **orchestrator** — it delegates quality prediction to a
swappable decision algorithm (MLP, Random Forest, etc.) selected via config.

The public API (decide(), create_manual_decision(), export_to_dict()) is unchanged.
"""

import numpy as np
import yaml
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("backend.modules.decision_module")


# ──────────────────────────────────────────────────────────────────────
# Data Classes (UNCHANGED — same as original)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class CompressionParameters:
    """Compression parameters for a single region"""
    region_id: str
    quality: int
    codec: str
    codec_settings: Dict[str, Any]
    estimated_compression_ratio: float
    target_ssim: float
    priority: int


@dataclass
class CodecSelection:
    """Selected codec with settings"""
    codec: str
    global_quality: int
    supports_variable_quality: bool
    codec_settings: Dict[str, Any]
    estimated_file_size_bytes: int
    predicted_ssim: float
    selection_confidence: float


@dataclass
class DecisionOutput:
    """Complete output from Decision Module"""
    region_parameters: List[CompressionParameters]
    codec_selection: CodecSelection
    estimated_total_size_bytes: int
    estimated_size_reduction_percent: float
    predicted_average_ssim: float
    ssim_distribution: Dict[str, float]
    processing_time_ms: float
    model_used: str
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────
# Decision Module — Orchestrator
# ──────────────────────────────────────────────────────────────────────

class DecisionModule:
    """
    Decision Module (Orchestrator)

    Delegates quality prediction to a swappable decision algorithm.
    Public API is identical to the original module.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self._algorithm = None

        # Initialize the selected decision algorithm
        self._init_algorithm()

        algo_name = self.config.get('decision_algorithm', 'mlp')
        trained = self._algorithm.is_trained() if self._algorithm else False
        logger.info(
            f"DecisionModule initialized "
            f"(Algorithm: {algo_name}, Trained: {trained})"
        )

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f) or {}

        return {
            'decision_algorithm': 'mlp',
            'mlp_model_path': 'models/decision_mlp.pth',
            'rf_model_path': 'models/decision_rf.joblib',
            'target_file_size_ratio': 0.5,
            'target_average_ssim': 0.85,
            'min_quality': 30,
            'max_quality': 95,
            'ssim_target_min': 0.90,
            'ssim_target_max': 0.95,
            'roi_quality_cap_offset': 10,
            'roni_quality_cap_offset': 20,
            'codec_priority': ['jpeg', 'webp', 'png'],
            'enable_variable_quality': True,
            'codec_settings': {
                'jpeg': {'optimize': True, 'progressive': True, 'subsampling': '4:2:0'},
                'png': {'compression': 6, 'optimize': True},
                'heic': {'quality': 85, 'speed': 4}
            },
            'ssim_weights': {
                'high_importance': 0.90,
                'medium_importance': 0.80,
                'low_importance': 0.70,
                'background': 0.60
            }
        }

    def _init_algorithm(self) -> None:
        """Instantiate the selected decision algorithm via registry."""
        from backend.modules.algorithms.registry import ALGORITHM_REGISTRY
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm

        # Ensure algorithms are registered
        if not ALGORITHM_REGISTRY.list_algorithms("decision"):
            ALGORITHM_REGISTRY.register("decision", "mlp", MLPDecisionAlgorithm)
            ALGORITHM_REGISTRY.register("decision", "random_forest", RandomForestDecisionAlgorithm)

        algo_name = self.config.get('decision_algorithm', 'mlp')
        logger.info(f"[Decision] Using decision algorithm: {algo_name}")
        self._algorithm = ALGORITHM_REGISTRY.create("decision", algo_name, self.config)

    def create_manual_decision(
        self,
        detection_output: Dict[str, Any],
        roi_quality: int,
        bg_quality: int,
        original_file_size: int,
        max_quality_cap: Optional[int] = None
    ) -> Dict[str, Any]:
        """Create decision output with manual quality settings (bypasses algorithm)."""
        start_time = datetime.now()

        if max_quality_cap is not None:
            roi_quality = min(roi_quality, max_quality_cap)
            bg_quality = min(bg_quality, max_quality_cap)

        roi_regions = detection_output.get('roi_regions', [])
        background = detection_output.get('background_region', {})

        region_parameters = []

        for region in roi_regions:
            params = CompressionParameters(
                region_id=region['region_id'],
                quality=roi_quality,
                codec='jpeg',
                codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
                estimated_compression_ratio=0.3,
                target_ssim=0.85,
                priority=1
            )
            region_parameters.append(params)

        if background:
            params = CompressionParameters(
                region_id=background.get('region_id', 'background'),
                quality=bg_quality,
                codec='jpeg',
                codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
                estimated_compression_ratio=0.5,
                target_ssim=0.70,
                priority=2
            )
            region_parameters.append(params)

        codec_selection = CodecSelection(
            codec='jpeg',
            global_quality=roi_quality,
            supports_variable_quality=True,
            codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
            estimated_file_size_bytes=int(original_file_size * 0.4),
            predicted_ssim=0.80,
            selection_confidence=1.0
        )

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        decision_output = DecisionOutput(
            region_parameters=region_parameters,
            codec_selection=codec_selection,
            estimated_total_size_bytes=int(original_file_size * 0.4),
            estimated_size_reduction_percent=60.0,
            predicted_average_ssim=0.80,
            ssim_distribution={'min': 0.70, 'max': 0.85, 'mean': 0.80, 'std': 0.05},
            processing_time_ms=processing_time,
            model_used='Manual',
            timestamp=datetime.now().isoformat(),
            metadata={'mode': 'manual', 'roi_quality': roi_quality, 'bg_quality': bg_quality}
        )

        logger.info(f"Manual decision: ROI={roi_quality}%, BG={bg_quality}%")
        return self.export_to_dict(decision_output)

    def decide(
        self,
        detection_output: Dict[str, Any],
        original_file_size: int,
        original_format: str,
        user_preferences: Optional[Dict[str, Any]] = None,
        max_quality_cap: Optional[int] = None
    ) -> DecisionOutput:
        """Main decision function — delegates to active algorithm."""
        start_time = datetime.now()

        roi_regions = detection_output.get('roi_regions', [])
        background = detection_output.get('background_region', {})
        detection_metadata = detection_output.get('detection_metadata', {})

        region_parameters = []

        # Process each ROI region
        for region in roi_regions:
            quality = self._algorithm.predict_quality(
                region, detection_metadata, max_quality_cap=max_quality_cap
            )
            params = CompressionParameters(
                region_id=region['region_id'],
                quality=quality,
                codec='jpeg',
                codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
                estimated_compression_ratio=0.3,
                target_ssim=self.config.get('ssim_weights', {}).get('high_importance', 0.90),
                priority=1
            )
            region_parameters.append(params)

        # Process background
        if background:
            quality = self._algorithm.predict_quality(
                background, detection_metadata, max_quality_cap=max_quality_cap
            )
            params = CompressionParameters(
                region_id=background.get('region_id', 'background'),
                quality=quality,
                codec='jpeg',
                codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
                estimated_compression_ratio=0.5,
                target_ssim=self.config.get('ssim_weights', {}).get('background', 0.60),
                priority=2
            )
            region_parameters.append(params)

        # Codec selection
        global_quality = 70
        if max_quality_cap is not None:
            global_quality = min(global_quality, max_quality_cap)

        codec_selection = CodecSelection(
            codec='jpeg',
            global_quality=global_quality,
            supports_variable_quality=True,
            codec_settings=self.config.get('codec_settings', {}).get('jpeg', {}),
            estimated_file_size_bytes=int(original_file_size * 0.4),
            predicted_ssim=0.85,
            selection_confidence=0.9
        )

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        algo_name = self.config.get('decision_algorithm', 'mlp')
        trained = self._algorithm.is_trained() if self._algorithm else False

        # ── Log auto compression quality choices to terminal ──
        cap_label = f" (ImageMagick estimate: {max_quality_cap})" if max_quality_cap else ""
        print(f"[Decision] Auto compression quality{cap_label}:")
        for p in region_parameters:
            region_type = "RONI" if p.region_id == background.get('region_id', 'background') else "ROI"
            print(f"[Decision]   {region_type} (region {p.region_id}): Q{p.quality}")
        logger.info(
            f"Auto decision: "
            + ", ".join(
                f"{('RONI' if p.region_id == background.get('region_id', 'background') else 'ROI')} "
                f"Q{p.quality}"
                for p in region_parameters
            )
        )

        return DecisionOutput(
            region_parameters=region_parameters,
            codec_selection=codec_selection,
            estimated_total_size_bytes=int(original_file_size * 0.4),
            estimated_size_reduction_percent=60.0,
            predicted_average_ssim=0.85,
            ssim_distribution={'min': 0.70, 'max': 0.90, 'mean': 0.85, 'std': 0.05},
            processing_time_ms=processing_time,
            model_used=f"{algo_name.upper()}" if trained else "Default",
            timestamp=datetime.now().isoformat()
        )

    def export_to_dict(self, decision_output: DecisionOutput) -> Dict[str, Any]:
        """Export DecisionOutput to dictionary (UNCHANGED)."""
        return {
            'region_parameters': [asdict(p) for p in decision_output.region_parameters],
            'codec_selection': asdict(decision_output.codec_selection),
            'estimated_total_size_bytes': decision_output.estimated_total_size_bytes,
            'estimated_size_reduction_percent': decision_output.estimated_size_reduction_percent,
            'predicted_average_ssim': decision_output.predicted_average_ssim,
            'ssim_distribution': decision_output.ssim_distribution,
            'processing_time_ms': decision_output.processing_time_ms,
            'model_used': decision_output.model_used,
            'timestamp': decision_output.timestamp,
            'metadata': decision_output.metadata
        }


def validate_decision_output(decision_dict: Dict[str, Any]) -> bool:
    required_keys = ['region_parameters', 'codec_selection', 'processing_time_ms']
    return all(key in decision_dict for key in required_keys)