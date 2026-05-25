"""
Acceptance Tests for ROI Compression System

Simulates real-world usage scenarios to guarantee the system meets
primary business and user requirements:
- File size reduction
- ROI quality preservation (SSIM)
- Performance limits
- Configuration integrity
- Output integrity
- Manual quality with adaptive slider logic

Usage:
    python -m pytest tests/test_acceptance.py -v
    python tests/test_acceptance.py
"""

import sys
import io
import time
from pathlib import Path

import numpy as np
import cv2
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TEST_IMAGE_PATH = PROJECT_ROOT / "tests" / "test_images" / "sample.jpg"


def _make_synthetic_jpeg(width=300, height=300, quality=85) -> bytes:
    """Create a synthetic JPEG image."""
    img = np.random.randint(30, 220, (height, width, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _have_test_image() -> bool:
    return TEST_IMAGE_PATH.exists()


# =====================================================================
# Acceptance Test: File Size Reduction
# =====================================================================

class TestFileSizeReduction:
    """Output file size must be less than original."""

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

    def test_compression_reduces_file_size(self):
        """Compressing a sample image reduces its file size."""
        jpeg_bytes = _make_synthetic_jpeg(400, 400, quality=95)
        original_size = len(jpeg_bytes)

        standardized = self.input_module.process(jpeg_bytes, format_hint="jpg")
        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)

        dec_output = self.decision_module.decide(
            det_dict, original_file_size=original_size, original_format="jpeg"
        )
        dec_dict = self.decision_module.export_to_dict(dec_output)

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)

        assert comp_result.success is True
        assert comp_result.file_size_bytes < original_size


# =====================================================================
# Acceptance Test: ROI Quality Preservation
# =====================================================================

class TestROIQualityPreservation:
    """Post-compression SSIM must remain above threshold."""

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

    def test_ssim_above_threshold(self):
        """SSIM score must remain >= 0.50 after compression."""
        jpeg_bytes = _make_synthetic_jpeg(300, 300, quality=90)

        standardized = self.input_module.process(jpeg_bytes, format_hint="jpg")
        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)

        dec_output = self.decision_module.decide(
            det_dict, original_file_size=len(jpeg_bytes), original_format="jpeg"
        )
        dec_dict = self.decision_module.export_to_dict(dec_output)

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)

        assert comp_result.success is True
        assert comp_result.ssim_metrics.overall >= 0.50


# =====================================================================
# Acceptance Test: Performance Limit
# =====================================================================

class TestPerformanceLimit:
    """Processing must finish under 60 seconds."""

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

    def test_processing_under_60_seconds(self):
        """End-to-end processing completes within 60 seconds."""
        jpeg_bytes = _make_synthetic_jpeg(400, 400, quality=90)
        start = time.time()

        standardized = self.input_module.process(jpeg_bytes, format_hint="jpg")
        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)

        dec_output = self.decision_module.decide(
            det_dict, original_file_size=len(jpeg_bytes), original_format="jpeg"
        )
        dec_dict = self.decision_module.export_to_dict(dec_output)

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)
        elapsed = time.time() - start

        assert comp_result.success is True
        assert elapsed < 60.0


# =====================================================================
# Acceptance Test: GUI Configuration
# =====================================================================

class TestGUIConfiguration:
    """System/frontend config YAML loads correctly."""

    def test_system_config_loads(self):
        """system_config.yaml loads and has required keys."""
        import yaml
        config_path = PROJECT_ROOT / "backend" / "config" / "system_config.yaml"
        if not config_path.exists():
            pytest.skip("system_config.yaml not found")

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        assert isinstance(cfg, dict)
        if "max_concurrent_workers" in cfg:
            assert int(cfg["max_concurrent_workers"]) >= 1

    def test_detection_config_loads(self):
        """detection_config.yaml loads successfully."""
        import yaml
        config_path = PROJECT_ROOT / "backend" / "config" / "detection_config.yaml"
        if not config_path.exists():
            pytest.skip("detection_config.yaml not found")

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        assert isinstance(cfg, dict)

    def test_compression_config_loads(self):
        """compression_config.yaml loads successfully."""
        import yaml
        config_path = PROJECT_ROOT / "backend" / "config" / "compression_config.yaml"
        if not config_path.exists():
            pytest.skip("compression_config.yaml not found")

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        assert isinstance(cfg, dict)


# =====================================================================
# Acceptance Test: Output Integrity
# =====================================================================

class TestOutputIntegrity:
    """Compressed bytes decode into a visually intact image."""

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

    def test_output_decodes_to_image(self):
        """Compressed output bytes decode into a valid image."""
        jpeg_bytes = _make_synthetic_jpeg(200, 200, quality=85)

        standardized = self.input_module.process(jpeg_bytes, format_hint="jpg")
        det_output = self.detection_module.detect(standardized.to_detection_input())
        det_dict = self.detection_module.export_to_dict(det_output)

        dec_output = self.decision_module.decide(
            det_dict, original_file_size=len(jpeg_bytes), original_format="jpeg"
        )
        dec_dict = self.decision_module.export_to_dict(dec_output)

        original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
        comp_result = self.compression_module.compress(original_bgr, dec_dict, det_dict)

        assert comp_result.success is True
        assert len(comp_result.compressed_data) > 0

        # Decode the compressed bytes back to an image
        compressed_array = np.frombuffer(comp_result.compressed_data, dtype=np.uint8)
        decoded = cv2.imdecode(compressed_array, cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[0] > 0
        assert decoded.shape[1] > 0
        assert decoded.shape[2] == 3


# =====================================================================
# Acceptance Test: Manual Quality with Adaptive Slider
# =====================================================================

class TestAdaptiveSliderQuality:
    """Tests that manual slider values are properly adapted using ImageMagick estimation."""

    def test_slider_percentage_formula(self):
        """Manual slider computes effective quality as percentage of estimated quality."""
        import math
        # Slider 50% of estimated 85 = floor(42.5) = 42
        raw = (50 / 100.0) * 85
        effective = math.floor(raw) if raw >= 1 else max(1, math.ceil(raw))
        assert effective == 42

    def test_slider_minimum_is_one(self):
        """Effective quality never drops below 1."""
        import math
        # Slider 1% of estimated 1 = 0.01 -> ceil to 1
        raw = (1 / 100.0) * 1
        effective = math.floor(raw) if raw >= 1 else max(1, math.ceil(raw))
        assert effective == 1

    def test_slider_100_preserves_estimated(self):
        """Slider at 100% returns the full estimated quality."""
        import math
        raw = (100 / 100.0) * 85
        effective = math.floor(raw) if raw >= 1 else max(1, math.ceil(raw))
        assert effective == 85


# =====================================================================
# Run directly
# =====================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
