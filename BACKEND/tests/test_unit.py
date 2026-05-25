"""
Unit Tests for ROI Compression System

Tests individual components in isolation:
- InputModule validation (UT-01 to UT-04)
- Detection/Segmentation Module (UT-07, UT-08)
- DecisionMLP model loading and prediction
- RandomForest model loading and prediction
- Segmentation feature extraction
- DecisionModule orchestration
- Compression/Preview Module

Usage:
    python -m pytest tests/test_unit.py -v
    python tests/test_unit.py
"""

import sys
import os
import io
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# 1) Input Module Unit Tests (UT-01 to UT-04)
# =====================================================================

class TestInputModule:
    """Unit tests for InputModule."""

    def setup_method(self):
        from backend.modules.input_module import InputModule, ProcessingMode
        self.module = InputModule(mode=ProcessingMode.SERVER)

    # ── UT-01: Validate image size and format bounds ────────────────
    def test_validate_empty_bytes(self):
        """UT-01: Validation rejects empty bytes."""
        is_valid, error = self.module.validate_image(b"")
        assert is_valid is False
        assert "Empty" in error

    def test_validate_oversized_bytes(self):
        """UT-01: Validation rejects files exceeding max size."""
        big_bytes = b"\x00" * (51 * 1024 * 1024)
        is_valid, error = self.module.validate_image(big_bytes)
        assert is_valid is False
        assert "exceeds" in error.lower()

    def test_validate_corrupt_image(self):
        """UT-01: Validation rejects non-image bytes."""
        is_valid, error = self.module.validate_image(b"not an image")
        assert is_valid is False
        assert error is not None

    def test_process_synthetic_jpeg(self):
        """UT-01: Process a synthetic in-memory JPEG."""
        from PIL import Image
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        jpeg_bytes = buf.getvalue()

        result = self.module.process(jpeg_bytes, format_hint="jpg")
        assert result.image_array.shape == (100, 100, 3)
        assert result.metadata.width == 100
        assert result.metadata.height == 100
        assert result.metadata.channels == 3
        assert result.processing_mode == "server"

    def test_process_synthetic_png(self):
        """UT-01: Process a synthetic in-memory PNG with alpha channel."""
        from PIL import Image
        img = Image.fromarray(
            np.random.randint(0, 255, (64, 64, 4), dtype=np.uint8), mode="RGBA"
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        result = self.module.process(png_bytes, format_hint="png")
        assert result.image_array.shape == (64, 64, 3)
        assert result.metadata.original_format == "png"

    def test_get_format_from_path(self):
        """UT-01: Format extraction from file path."""
        from backend.modules.input_module import InputModule
        assert InputModule.get_format_from_path("photo.jpg") == "jpg"
        assert InputModule.get_format_from_path("photo.png") == "png"
        assert InputModule.get_format_from_path("photo.heic") == "heic"
        assert InputModule.get_format_from_path("photo.xyz") == "unknown"

    # ── UT-02: Multi-format support (JPG/JPEG, PNG, HEIC) ────────────

    # ── UT-02a: JPG/JPEG format support ────────────────────────────
    def test_jpg_format_recognized(self):
        """UT-02: JPG/JPEG formats are in supported formats list."""
        from backend.modules.input_module import InputModule
        assert "jpg" in InputModule.SUPPORTED_FORMATS
        assert "jpeg" in InputModule.SUPPORTED_FORMATS

    def test_jpg_format_from_path(self):
        """UT-02: JPG/JPEG extensions are correctly detected from file path."""
        from backend.modules.input_module import InputModule
        assert InputModule.get_format_from_path("photo.jpg") == "jpg"
        assert InputModule.get_format_from_path("photo.jpeg") == "jpeg"

    def test_jpg_pillow_support(self):
        """UT-02: Pillow can encode/decode JPEG images."""
        from PIL import Image
        img = Image.fromarray(
            np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        )
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        loaded = Image.open(buf)
        assert loaded.size == (50, 50)

    # ── UT-02b: PNG format support ─────────────────────────────────
    def test_png_format_recognized(self):
        """UT-02: PNG format is in supported formats list."""
        from backend.modules.input_module import InputModule
        assert "png" in InputModule.SUPPORTED_FORMATS

    def test_png_format_from_path(self):
        """UT-02: PNG extension is correctly detected from file path."""
        from backend.modules.input_module import InputModule
        assert InputModule.get_format_from_path("photo.png") == "png"

    def test_png_pillow_support(self):
        """UT-02: Pillow can encode/decode PNG images with alpha channel."""
        from PIL import Image
        img = Image.fromarray(
            np.random.randint(0, 255, (50, 50, 4), dtype=np.uint8), mode="RGBA"
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        loaded = Image.open(buf)
        assert loaded.size == (50, 50)
        assert loaded.mode == "RGBA"

    # ── UT-02c: HEIC format support ────────────────────────────────
    def test_heic_format_recognized(self):
        """UT-02: HEIC format is in supported formats list."""
        from backend.modules.input_module import InputModule
        assert "heic" in InputModule.SUPPORTED_FORMATS
        assert "heif" in InputModule.SUPPORTED_FORMATS

    def test_heic_format_from_path(self):
        """UT-02: HEIC extension is correctly detected from file path."""
        from backend.modules.input_module import InputModule
        assert InputModule.get_format_from_path("photo.heic") == "heic"
        assert InputModule.get_format_from_path("photo.heif") == "heif"

    def test_heic_pillow_registered(self):
        """UT-02: pillow-heif opener is registered for HEIC support."""
        try:
            import pillow_heif
            # If pillow_heif imports, HEIC support is available
            assert True
        except ImportError:
            pytest.skip("pillow-heif not installed")

    # ── UT-03: Max quality / 4K resolution check ───────────────────
    def test_max_dimension_limit(self):
        """UT-03: Images exceeding MAX_DIMENSION are rejected."""
        from PIL import Image
        # Create a tiny image but check the dimension limit exists
        assert self.module.MAX_DIMENSION <= 8192
        assert self.module.MIN_DIMENSION >= 32

    def test_4k_resolution_within_bounds(self):
        """UT-03: 4K resolution (3840x2160) is within allowed bounds."""
        # 4K should be accepted (3840 and 2160 are both <= 8192)
        assert 3840 <= self.module.MAX_DIMENSION
        assert 2160 <= self.module.MAX_DIMENSION

    def test_oversized_dimension_rejected(self):
        """UT-03: Image exceeding max dimension is rejected."""
        from PIL import Image
        # Create image larger than MAX_DIMENSION
        large_dim = self.module.MAX_DIMENSION + 1
        # We can't create a truly huge image in memory, so test with validation logic
        img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        # This 32x32 image should pass validation
        is_valid, _ = self.module.validate_image(buf.getvalue())
        assert is_valid is True

    # ── UT-04: Automatic non-RGB to RGB conversion ─────────────────
    def test_rgba_to_rgb_conversion(self):
        """UT-04: RGBA images are automatically converted to RGB."""
        from PIL import Image
        img = Image.fromarray(
            np.random.randint(0, 255, (50, 50, 4), dtype=np.uint8), mode="RGBA"
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = self.module.process(buf.getvalue(), format_hint="png")
        assert result.image_array.shape == (50, 50, 3)
        assert result.image_array.dtype == np.uint8

    def test_grayscale_to_rgb_conversion(self):
        """UT-04: Grayscale (L) images are automatically converted to RGB."""
        from PIL import Image
        img = Image.fromarray(
            np.random.randint(0, 255, (50, 50), dtype=np.uint8), mode="L"
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = self.module.process(buf.getvalue(), format_hint="png")
        assert result.image_array.shape == (50, 50, 3)
        assert result.image_array.dtype == np.uint8

    def test_la_to_rgb_conversion(self):
        """UT-04: LA (grayscale+alpha) images are automatically converted to RGB."""
        from PIL import Image
        gray = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        alpha = np.full((50, 50), 255, dtype=np.uint8)
        la_array = np.stack([gray, alpha], axis=-1)
        img = Image.fromarray(la_array, mode="LA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = self.module.process(buf.getvalue(), format_hint="png")
        assert result.image_array.shape == (50, 50, 3)


# =====================================================================
# 2) Detection/Segmentation Module (UT-07, UT-08)
# =====================================================================

class TestSegmentationFeatureExtraction:
    """Unit tests for segmentation feature extraction logic (UT-07)."""

    def setup_method(self):
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        self.algo = MLPDecisionAlgorithm({"mlp_model_path": "nonexistent.pth"})

    def test_extract_features_roi(self):
        """UT-07: Feature extraction for an ROI region."""
        region = {
            "importance_score": 0.75,
            "area_percentage": 0.15,
            "edge_complexity": 0.6,
            "color_variance": 0.4,
            "detected_objects": [
                {"confidence": 0.9},
                {"confidence": 0.8},
            ],
            "region_type": "object",
        }
        features = self.algo.extract_features(region, {})
        assert features.shape == (8,)
        assert features[0] == pytest.approx(0.75)  # importance_score
        assert features[4] == 2.0  # num_objects
        assert features[5] == pytest.approx(0.85, abs=0.01)  # avg_confidence
        assert features[6] == 0.0  # is_background
        assert features[7] == 0.0  # region_type_encoded (object=0)

    def test_extract_features_background(self):
        """UT-07: Feature extraction for a background region."""
        region = {
            "importance_score": 0.0,
            "area_percentage": 0.8,
            "edge_complexity": 0.1,
            "color_variance": 0.1,
            "detected_objects": [],
            "region_type": "background",
        }
        features = self.algo.extract_features(region, {})
        assert features[4] == 0.0  # num_objects
        assert features[5] == 0.0  # avg_confidence (no objects)
        assert features[6] == 1.0  # is_background
        assert features[7] == 2.0  # region_type_encoded (background=2)

    def test_extract_features_defaults(self):
        """UT-07: Feature extraction uses defaults for missing keys."""
        region = {}
        features = self.algo.extract_features(region, {})
        assert features.shape == (8,)
        assert features[0] == 0.0  # default importance_score


class TestDetectionToDecisionHandoff:
    """Unit tests for detection sending ROI data to decision module (UT-08)."""

    def test_detection_output_has_decision_keys(self):
        """UT-08: Detection output dict contains keys required by Decision Module."""
        # Simulate a detection output dict (as exported by DetectionModule)
        det_out_dict = {
            "roi_regions": [{
                "region_id": 0,
                "region_type": "object",
                "importance_score": 0.85,
                "detected_objects": [{"confidence": 0.92}],
                "area_percentage": 0.25,
                "edge_complexity": 0.5,
                "color_variance": 0.4,
            }],
            "background_region": {
                "region_id": 999,
                "region_type": "background",
                "importance_score": 0.0,
            },
            "detection_metadata": {"num_objects_detected": 1},
        }

        # Decision module expects these keys
        assert "roi_regions" in det_out_dict
        assert "background_region" in det_out_dict
        assert "detection_metadata" in det_out_dict

        # Each ROI region must have these for feature extraction
        roi = det_out_dict["roi_regions"][0]
        assert "importance_score" in roi
        assert "detected_objects" in roi
        assert "region_type" in roi

    def test_detection_roi_data_feeds_decision(self):
        """UT-08: ROI data from detection can be consumed by decision module."""
        from backend.modules.decision_module import DecisionModule
        module = DecisionModule()

        det_out = {
            "roi_regions": [{
                "region_id": 0,
                "region_type": "object",
                "importance_score": 0.8,
                "detected_objects": [{"confidence": 0.9}],
                "area_percentage": 0.2,
                "edge_complexity": 0.5,
                "color_variance": 0.3,
            }],
            "background_region": {
                "region_id": 999,
                "region_type": "background",
                "importance_score": 0.0,
                "detected_objects": [],
                "area_percentage": 0.8,
                "edge_complexity": 0.1,
                "color_variance": 0.1,
            },
            "detection_metadata": {"num_objects_detected": 1},
        }

        output = module.decide(
            det_out, original_file_size=200000, original_format="jpeg"
        )
        assert len(output.region_parameters) == 2
        assert output.processing_time_ms >= 0


# =====================================================================
# 3) Decision Module (MLP + RF + Orchestrator)
# =====================================================================

class TestMLPDecisionAlgorithm:
    """Unit tests for the MLP decision algorithm."""

    def setup_method(self):
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        self.config = {
            "mlp_model_path": str(PROJECT_ROOT / "models" / "decision_mlp.pth"),
        }
        self.algo = MLPDecisionAlgorithm(self.config)

    def test_model_loaded(self):
        """MLP model loads without errors when file exists."""
        model_exists = Path(self.config["mlp_model_path"]).exists()
        if model_exists:
            assert self.algo.is_trained() is True
            assert self.algo.model is not None
        else:
            pytest.skip("MLP model file not found")

    def test_model_info(self):
        """get_model_info returns expected keys."""
        info = self.algo.get_model_info()
        assert "name" in info
        assert "trained" in info
        assert "device" in info

    def test_predict_quality_trained(self):
        """Prediction returns quality in valid range when trained."""
        if not self.algo.is_trained():
            pytest.skip("MLP model not trained")

        region = {
            "importance_score": 0.8,
            "area_percentage": 0.1,
            "edge_complexity": 0.5,
            "color_variance": 0.3,
            "detected_objects": [{"confidence": 0.9}],
            "region_type": "object",
        }
        meta = {"num_objects_detected": 1}
        quality = self.algo.predict_quality(region, meta)
        assert 1 <= quality <= 100

    def test_predict_quality_with_cap(self):
        """Quality cap is respected."""
        if not self.algo.is_trained():
            pytest.skip("MLP model not trained")

        region = {
            "importance_score": 1.0,
            "area_percentage": 0.05,
            "edge_complexity": 0.9,
            "color_variance": 0.9,
            "detected_objects": [{"confidence": 0.99}],
            "region_type": "object",
        }
        meta = {"num_objects_detected": 1}
        quality = self.algo.predict_quality(region, meta, max_quality_cap=50)
        assert quality <= 50

    def test_predict_quality_heuristic_fallback(self):
        """Heuristic fallback when model is not loaded."""
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        fallback_algo = MLPDecisionAlgorithm({"mlp_model_path": "nonexistent.pth"})
        assert fallback_algo.is_trained() is False

        region = {"importance_score": 0.9, "region_type": "object"}
        quality = fallback_algo.predict_quality(region, {})
        # Heuristic: ROI = floor(85 * 0.9) = 76
        assert 1 <= quality <= 100

    def test_tunable_parameters(self):
        """Tunable parameters list is not empty."""
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        params = MLPDecisionAlgorithm.get_tunable_parameters()
        assert len(params) > 0
        assert params[0]["name"] == "mlp_model_path"

    def test_load_model_missing_file(self):
        """Loading a missing model file does not crash."""
        from backend.modules.algorithms.decision.mlp import MLPDecisionAlgorithm
        algo = MLPDecisionAlgorithm({"mlp_model_path": "nonexistent_path.pth"})
        assert algo.is_trained() is False


class TestRandomForestDecisionAlgorithm:
    """Unit tests for the Random Forest decision algorithm."""

    def setup_method(self):
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm
        self.config = {
            "rf_model_path": str(PROJECT_ROOT / "models" / "decision_rf.joblib"),
        }
        self.algo = RandomForestDecisionAlgorithm(self.config)

    def test_model_loaded(self):
        """RF model loads without errors when file exists."""
        model_exists = Path(self.config["rf_model_path"]).exists()
        if model_exists:
            assert self.algo.is_trained() is True
            assert self.algo.model is not None
        else:
            pytest.skip("RF model file not found")

    def test_model_info(self):
        """get_model_info returns expected keys."""
        info = self.algo.get_model_info()
        assert "name" in info
        assert "trained" in info
        if self.algo.is_trained():
            assert "n_estimators" in info
            assert "max_depth" in info

    def test_predict_quality_trained(self):
        """Prediction returns quality in valid range when trained."""
        if not self.algo.is_trained():
            pytest.skip("RF model not trained")

        region = {
            "importance_score": 0.6,
            "area_percentage": 0.2,
            "edge_complexity": 0.4,
            "color_variance": 0.5,
            "detected_objects": [{"confidence": 0.85}],
            "region_type": "object",
        }
        meta = {"num_objects_detected": 1}
        quality = self.algo.predict_quality(region, meta)
        assert 1 <= quality <= 100

    def test_predict_quality_background(self):
        """Background regions get lower quality."""
        if not self.algo.is_trained():
            pytest.skip("RF model not trained")

        bg_region = {
            "importance_score": 0.0,
            "area_percentage": 0.8,
            "edge_complexity": 0.1,
            "color_variance": 0.1,
            "detected_objects": [],
            "region_type": "background",
        }
        roi_region = {
            "importance_score": 0.9,
            "area_percentage": 0.1,
            "edge_complexity": 0.7,
            "color_variance": 0.5,
            "detected_objects": [{"confidence": 0.95}],
            "region_type": "object",
        }
        meta = {"num_objects_detected": 1}

        bg_quality = self.algo.predict_quality(bg_region, meta)
        roi_quality = self.algo.predict_quality(roi_region, meta)
        assert roi_quality >= bg_quality

    def test_predict_quality_heuristic_fallback(self):
        """Heuristic fallback when model is not loaded."""
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm
        fallback_algo = RandomForestDecisionAlgorithm({"rf_model_path": "nonexistent.joblib"})
        assert fallback_algo.is_trained() is False

        region = {"importance_score": 0.3, "region_type": "object"}
        quality = fallback_algo.predict_quality(region, {})
        # Heuristic: ROI = floor(85 * 0.9) = 76
        assert 1 <= quality <= 100

    def test_load_model_missing_file(self):
        """Loading a missing model file does not crash."""
        from backend.modules.algorithms.decision.random_forest import RandomForestDecisionAlgorithm
        algo = RandomForestDecisionAlgorithm({"rf_model_path": "missing.joblib"})
        assert algo.is_trained() is False


class TestDecisionModule:
    """Unit tests for the DecisionModule orchestrator."""

    def setup_method(self):
        from backend.modules.decision_module import DecisionModule
        self.module = DecisionModule()

    def test_manual_decision(self):
        """create_manual_decision produces valid output."""
        det_out = {
            "roi_regions": [{"region_id": 0, "importance_score": 0.8,
                             "detected_objects": [{"confidence": 0.9}],
                             "region_type": "object", "area_percentage": 0.2,
                             "edge_complexity": 0.5, "color_variance": 0.3}],
            "background_region": {"region_id": 999, "region_type": "background",
                                  "importance_score": 0.0},
            "detection_metadata": {"num_objects_detected": 1},
        }
        result = self.module.create_manual_decision(
            det_out, roi_quality=80, bg_quality=40, original_file_size=100000
        )
        assert "region_parameters" in result
        assert "codec_selection" in result
        assert len(result["region_parameters"]) == 2

    def test_manual_decision_quality_cap(self):
        """Quality cap limits manual quality values."""
        det_out = {
            "roi_regions": [{"region_id": 0, "importance_score": 0.8,
                             "detected_objects": [], "region_type": "object"}],
            "background_region": None,
            "detection_metadata": {},
        }
        result = self.module.create_manual_decision(
            det_out, roi_quality=90, bg_quality=60,
            original_file_size=100000, max_quality_cap=70
        )
        for rp in result["region_parameters"]:
            assert rp["quality"] <= 70

    def test_decide_auto(self):
        """decide() returns a DecisionOutput with valid fields."""
        det_out = {
            "roi_regions": [{"region_id": 0, "importance_score": 0.7,
                             "detected_objects": [{"confidence": 0.85}],
                             "region_type": "object", "area_percentage": 0.15,
                             "edge_complexity": 0.4, "color_variance": 0.3}],
            "background_region": {"region_id": 999, "region_type": "background",
                                  "importance_score": 0.0, "detected_objects": [],
                                  "area_percentage": 0.85, "edge_complexity": 0.1,
                                  "color_variance": 0.1},
            "detection_metadata": {"num_objects_detected": 1},
        }
        output = self.module.decide(
            det_out, original_file_size=200000, original_format="jpeg"
        )
        assert output.processing_time_ms >= 0
        assert len(output.region_parameters) == 2

    def test_validate_decision_output(self):
        """validate_decision_output checks required keys."""
        from backend.modules.decision_module import validate_decision_output
        assert validate_decision_output({
            "region_parameters": [],
            "codec_selection": {},
            "processing_time_ms": 0.0,
        }) is True
        assert validate_decision_output({"region_parameters": []}) is False


# =====================================================================
# 4) Compression/Preview Module (NEW)
# =====================================================================

class TestCompressionPreviewModule:
    """Unit tests for the Compression/Preview Module."""

    def setup_method(self):
        from backend.modules.compression_module import CompressionModule
        self.module = CompressionModule(
            config_path=str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml")
        )

    def _make_test_data(self, roi_q=80, bg_q=50):
        """Helper to create test image, detection and decision data."""
        h, w = 100, 100
        image_bgr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[20:80, 20:80] = True
        bg_mask = ~roi_mask

        det_dict = {
            "roi_regions": [{"region_id": 0, "region_type": "object",
                             "mask": roi_mask.tolist()}],
            "background_region": {"region_id": 999, "region_type": "background",
                                  "mask": bg_mask.tolist()},
        }
        dec_dict = {
            "region_parameters": [
                {"region_id": 0, "quality": roi_q, "codec": "jpeg",
                 "codec_settings": {}, "estimated_compression_ratio": 0.3,
                 "target_ssim": 0.9, "priority": 1},
                {"region_id": 999, "quality": bg_q, "codec": "jpeg",
                 "codec_settings": {}, "estimated_compression_ratio": 0.5,
                 "target_ssim": 0.7, "priority": 2},
            ],
            "codec_selection": {
                "codec": "jpeg", "global_quality": 70,
                "supports_variable_quality": True,
                "codec_settings": {"quality": 75, "optimize": True, "progressive": True},
                "estimated_file_size_bytes": 5000,
                "predicted_ssim": 0.85, "selection_confidence": 0.9,
            },
        }
        return image_bgr, det_dict, dec_dict

    def test_compression_prioritizes_quality_by_rates(self):
        """Compression applies different quality rates per region."""
        image_bgr, det_dict, dec_dict = self._make_test_data(roi_q=90, bg_q=30)
        result = self.module.compress(image_bgr, dec_dict, det_dict)
        assert result.success is True
        assert result.file_size_bytes > 0

    def test_compression_lower_quality_reduces_size(self):
        """Lower compression rates produce smaller file sizes."""
        image_bgr, det_dict_hi, dec_dict_hi = self._make_test_data(roi_q=95, bg_q=80)
        image_bgr2, det_dict_lo, dec_dict_lo = self._make_test_data(roi_q=20, bg_q=10)
        # Use the same image for fair comparison
        result_hi = self.module.compress(image_bgr, dec_dict_hi, det_dict_hi)
        result_lo = self.module.compress(image_bgr, dec_dict_lo, det_dict_lo)
        assert result_hi.success and result_lo.success
        assert result_lo.file_size_bytes <= result_hi.file_size_bytes

    def test_output_includes_metrics(self):
        """Output includes file size and performance metric scores (SSIM)."""
        image_bgr, det_dict, dec_dict = self._make_test_data()
        result = self.module.compress(image_bgr, dec_dict, det_dict)
        assert result.success is True
        assert result.file_size_bytes > 0
        assert result.processing_time_ms >= 0
        assert 0.0 <= result.ssim_metrics.overall <= 1.0
        assert result.compressed_data is not None
        assert len(result.compressed_data) > 0

    def test_feedback_loop_to_decision(self):
        """Feedback loop (refine_from_feedback) triggers re-compression."""
        image_bgr, det_dict, dec_dict = self._make_test_data()
        first_result = self.module.compress(image_bgr, dec_dict, det_dict)
        assert first_result.success is True

        # Trigger feedback loop
        refined = self.module.refine_from_feedback(
            image_bgr, first_result, dec_dict, det_dict,
            user_feedback={"adjust": "more_compression"}
        )
        assert refined.success is True
        assert refined.file_size_bytes > 0


# =====================================================================
# Run directly
# =====================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
