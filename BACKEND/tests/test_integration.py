"""
Integration Tests for ROI Compression System

Tests module interactions across the full pipeline:
- Input -> Detection/Segmentation (data handoff)
- Detection/Segmentation -> Decision (quality assignment from real detection)
- Decision -> Compression (end-to-end compression)
- Full pipeline integration (Input -> Detection -> Decision -> Compression)
- Algorithm switching (MLP vs RF, SSIM vs MS-SSIM)
- Effective quality computation (slider % × estimated quality)

Usage:
    python -m pytest tests/test_integration.py -v
    python tests/test_integration.py
"""

import sys
import io
import math
import time
from pathlib import Path

import numpy as np
import cv2
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TEST_IMAGE_PATH = PROJECT_ROOT / "tests" / "test_images" / "sample.jpg"


def _make_synthetic_jpeg(width=200, height=200) -> bytes:
    """Create a synthetic JPEG image in memory."""
    img = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _have_test_image() -> bool:
    return TEST_IMAGE_PATH.exists()


# =====================================================================
# Input -> Detection/Segmentation Integration
# =====================================================================

class TestInputToDetection:
    """Tests that InputModule output is compatible with DetectionModule input."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from backend.modules.input_module import InputModule, ProcessingMode
        from backend.modules.detection_module import DetectionModule
        self.input_module = InputModule(mode=ProcessingMode.SERVER)
        self.detection_module = DetectionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "detection_config.yaml")
        )

    def test_input_output_format_for_detection(self):
        """InputModule output has the keys DetectionModule expects."""
        jpeg_bytes = _make_synthetic_jpeg()
        result = self.input_module.process(jpeg_bytes, format_hint="jpg")
        detection_input = result.to_detection_input()

        assert "image_array" in detection_input
        assert "metadata" in detection_input
        assert detection_input["image_array"].dtype == np.uint8
        assert len(detection_input["image_array"].shape) == 3
        assert detection_input["image_array"].shape[2] == 3

    @pytest.mark.skipif(not _have_test_image(), reason="No test image available")
    def test_full_input_to_detection_pipeline(self):
        """Run real Input -> Detection/Segmentation pipeline with test image."""
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_bytes = f.read()

        standardized = self.input_module.process(image_bytes, format_hint="jpg")
        detection_input = standardized.to_detection_input()
        det_output = self.detection_module.detect(detection_input)

        det_dict = self.detection_module.export_to_dict(det_output)
        assert "roi_regions" in det_dict
        assert "background_region" in det_dict
        assert "detection_metadata" in det_dict
        assert isinstance(det_dict["roi_regions"], list)


# =====================================================================
# Detection/Segmentation -> Decision Integration
# =====================================================================

class TestDetectionToDecision:
    """Tests that DetectionModule output is compatible with DecisionModule."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from backend.modules.decision_module import DecisionModule
        self.decision_module = DecisionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "decision_config.yaml")
        )

    def test_decision_from_synthetic_detection(self):
        """DecisionModule processes a synthetic detection output."""
        det_dict = {
            "roi_regions": [{
                "region_id": 0,
                "region_type": "object",
                "bbox": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.5, "y_max": 0.5},
                "mask": np.ones((100, 100), dtype=bool).tolist(),
                "importance_score": 0.85,
                "detected_objects": [
                    {"class_name": "person", "confidence": 0.92, "bbox": {}}
                ],
                "area_pixels": 10000,
                "area_percentage": 0.25,
                "edge_complexity": 0.5,
                "color_variance": 0.4,
            }],
            "background_region": {
                "region_id": 999,
                "region_type": "background",
                "bbox": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0},
                "mask": np.ones((100, 100), dtype=bool).tolist(),
                "importance_score": 0.0,
                "area_pixels": 30000,
                "area_percentage": 0.75,
                "edge_complexity": 0.1,
                "color_variance": 0.1,
                "detected_objects": [],
            },
            "detection_metadata": {
                "num_objects_detected": 1,
                "model": "yolov11n",
                "confidence_threshold": 0.25,
            },
        }

        output = self.decision_module.decide(
            det_dict, original_file_size=500000, original_format="jpeg"
        )
        assert output is not None
        assert len(output.region_parameters) == 2
        for rp in output.region_parameters:
            assert 1 <= rp.quality <= 100

    def test_decision_with_quality_cap(self):
        """Decision respects max_quality_cap from ImageMagick estimate."""
        det_dict = {
            "roi_regions": [{
                "region_id": 0,
                "region_type": "object",
                "importance_score": 1.0,
                "detected_objects": [{"confidence": 0.99}],
                "area_percentage": 0.3,
                "edge_complexity": 0.8,
                "color_variance": 0.7,
            }],
            "background_region": None,
            "detection_metadata": {"num_objects_detected": 1},
        }

        output = self.decision_module.decide(
            det_dict, original_file_size=500000,
            original_format="jpeg", max_quality_cap=60
        )
        for rp in output.region_parameters:
            assert rp.quality <= 60


# =====================================================================
# Decision -> Compression Integration
# =====================================================================

class TestDecisionToCompression:
    """Tests that Decision output feeds correctly into CompressionModule."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from backend.modules.compression_module import CompressionModule
        self.compression_module = CompressionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml")
        )

    def test_compression_from_manual_decision(self):
        """CompressionModule processes a manual decision output."""
        h, w = 200, 200
        image_bgr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)

        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[50:150, 50:150] = True
        bg_mask = ~roi_mask

        det_dict = {
            "roi_regions": [{"region_id": 0, "region_type": "object",
                             "mask": roi_mask.tolist()}],
            "background_region": {"region_id": 999, "region_type": "background",
                                  "mask": bg_mask.tolist()},
        }
        dec_dict = {
            "region_parameters": [
                {"region_id": 0, "quality": 80, "codec": "jpeg",
                 "codec_settings": {}, "estimated_compression_ratio": 0.3,
                 "target_ssim": 0.9, "priority": 1},
                {"region_id": 999, "quality": 50, "codec": "jpeg",
                 "codec_settings": {}, "estimated_compression_ratio": 0.5,
                 "target_ssim": 0.7, "priority": 2},
            ],
            "codec_selection": {
                "codec": "jpeg", "global_quality": 70,
                "supports_variable_quality": True,
                "codec_settings": {"quality": 75, "optimize": True, "progressive": True},
                "estimated_file_size_bytes": 10000,
                "predicted_ssim": 0.85, "selection_confidence": 0.9,
            },
        }

        result = self.compression_module.compress(image_bgr, dec_dict, det_dict)
        assert result.success is True
        assert result.file_size_bytes > 0
        assert result.compressed_data is not None
        assert len(result.compressed_data) > 0
        assert 0.0 <= result.ssim_metrics.overall <= 1.0


# =====================================================================
# Effective Quality Computation Integration
# =====================================================================

class TestEffectiveQualityComputation:
    """Tests for the slider % × estimated quality formula."""

    def test_compute_effective_quality_basic(self):
        """Slider 50% of estimated 85 = floor(42.5) = 42."""
        # Import the helper from main.py
        sys.path.insert(0, str(PROJECT_ROOT))
        from main import _compute_effective_quality

        result = _compute_effective_quality(50, 85)
        assert result == 42  # floor(0.50 * 85) = floor(42.5) = 42

    def test_compute_effective_quality_full(self):
        """Slider 100% of estimated 85 = 85."""
        from main import _compute_effective_quality
        result = _compute_effective_quality(100, 85)
        assert result == 85

    def test_compute_effective_quality_minimum(self):
        """Result never goes below 1."""
        from main import _compute_effective_quality
        result = _compute_effective_quality(1, 1)
        assert result >= 1

    def test_compute_effective_quality_very_low(self):
        """Very low slider on very low estimated quality still returns >= 1."""
        from main import _compute_effective_quality
        result = _compute_effective_quality(1, 2)
        assert result >= 1

    def test_compute_effective_quality_always_floor(self):
        """Always floors except when result < 1."""
        from main import _compute_effective_quality
        # 70% of 90 = 62.999... (floating point) -> floor = 62
        assert _compute_effective_quality(70, 90) == 62
        # 33% of 80 = 26.4 -> floor = 26
        assert _compute_effective_quality(33, 80) == 26
        # 1% of 50 = 0.5 -> < 1, so ceil to 1
        assert _compute_effective_quality(1, 50) == 1


# =====================================================================
# Full Pipeline Integration
# =====================================================================

class TestFullPipeline:
    """End-to-end pipeline tests: Input -> Detection -> Decision -> Compression."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from backend.modules.input_module import InputModule, ProcessingMode
        from backend.modules.detection_module import DetectionModule
        from backend.modules.decision_module import DecisionModule
        from backend.modules.compression_module import CompressionModule

        self.input_module = InputModule(mode=ProcessingMode.SERVER)
        self.detection_module = DetectionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "detection_config.yaml")
        )
        self.decision_module = DecisionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "decision_config.yaml")
        )
        self.compression_module = CompressionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml")
        )

    @pytest.mark.skipif(not _have_test_image(), reason="No test image available")
    def test_full_pipeline_auto_mode(self):
        """Full pipeline in auto (AI-driven) mode."""
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_bytes = f.read()
        original_size = len(image_bytes)

        standardized = self.input_module.process(image_bytes, format_hint="jpg")
        assert standardized.image_array.shape[2] == 3

        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)
        assert "roi_regions" in det_dict

        dec_output = self.decision_module.decide(
            det_dict, original_file_size=original_size, original_format="jpeg"
        )
        dec_dict = self.decision_module.export_to_dict(dec_output)
        assert "region_parameters" in dec_dict

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)
        assert comp_result.success is True
        assert comp_result.file_size_bytes > 0
        assert comp_result.ssim_metrics.overall > 0

    @pytest.mark.skipif(not _have_test_image(), reason="No test image available")
    def test_full_pipeline_manual_mode(self):
        """Full pipeline in manual mode (user-set quality values)."""
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_bytes = f.read()

        standardized = self.input_module.process(image_bytes, format_hint="jpg")
        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)

        dec_dict = self.decision_module.create_manual_decision(
            det_dict, roi_quality=85, bg_quality=45,
            original_file_size=len(image_bytes)
        )

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)
        assert comp_result.success is True


# =====================================================================
# Algorithm Switching Tests
# =====================================================================

class TestAlgorithmSwitching:
    """Tests that decision algorithms can be swapped at runtime."""

    def test_switch_mlp_to_rf(self):
        """Switch from MLP to Random Forest."""
        from backend.modules.decision_module import DecisionModule

        mlp_module = DecisionModule()
        assert mlp_module._algorithm is not None

        rf_config = {
            "decision_algorithm": "random_forest",
            "rf_model_path": str(PROJECT_ROOT / "models" / "decision_rf.joblib"),
        }
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm
        rf_algo = RandomForestDecisionAlgorithm(rf_config)
        assert rf_algo.get_model_info()["name"] == "Random Forest (scikit-learn)"

    def test_both_algorithms_produce_valid_output(self):
        """Both MLP and RF produce quality values in expected range."""
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm

        mlp = MLPDecisionAlgorithm({
            "mlp_model_path": str(PROJECT_ROOT / "models" / "decision_mlp.pth")
        })
        rf = RandomForestDecisionAlgorithm({
            "rf_model_path": str(PROJECT_ROOT / "models" / "decision_rf.joblib")
        })

        region = {
            "importance_score": 0.7,
            "area_percentage": 0.15,
            "edge_complexity": 0.5,
            "color_variance": 0.3,
            "detected_objects": [{"confidence": 0.88}],
            "region_type": "object",
        }
        meta = {"num_objects_detected": 1}

        if mlp.is_trained():
            q_mlp = mlp.predict_quality(region, meta)
            assert 1 <= q_mlp <= 100

        if rf.is_trained():
            q_rf = rf.predict_quality(region, meta)
            assert 1 <= q_rf <= 100


# =====================================================================
# Run directly
# =====================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
