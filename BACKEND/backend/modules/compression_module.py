"""
Compression/Preview Module for ROI-based Adaptive Image Compression

Module 4 in the 4-module pipeline (Input → Detection → Decision → Compression).

GPU-Optimized SSIM + FAT-TBP Support.
SSIM computation is delegated to a swappable SSIM algorithm strategy.
All other compression logic (region-based, FAT-TBP, encoding) is unchanged.
"""

import os
import io
import time
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import yaml

try:
    import torch
    TORCH_AVAILABLE = True
    TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    TORCH_CUDA = False

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORT = True
except ImportError:
    HEIC_SUPPORT = False
    logging.warning("pillow-heif not installed. HEIC support disabled.")

FAT_TBP_SUPPORT = True

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Data Classes (UNCHANGED)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class SSIMMetrics:
    overall: float
    per_region: Dict[str, float]
    min: float
    max: float
    mean: float
    std: float
    median: float
    timestamp: str


@dataclass
class CompressionResult:
    compressed_data: bytes
    file_size_bytes: int
    codec_used: str
    quality_used: int
    actual_compression_ratio: float
    ssim_metrics: SSIMMetrics
    processing_time_ms: float
    regions_compressed: int
    success: bool
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = None


@dataclass
class PreviewData:
    preview_image: bytes
    original_image: bytes
    ssim_before: float
    ssim_after: float
    side_by_side_preview: bytes
    compression_stats: Dict[str, Any]
    enhancement_data: Optional[Dict[str, Any]] = None


# ──────────────────────────────────────────────────────────────────────
# Compression Module — Orchestrator (SSIM strategy is swappable)
# ──────────────────────────────────────────────────────────────────────

class CompressionModule:
    """Compression/Preview Module with swappable SSIM algorithm and FAT-TBP."""

    def __init__(self, config_path: str = "backend/config/compression_config.yaml"):
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
        self.temp_dir = Path(self.config.get('temp_dir', 'temp/compressed'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        # Feature flags
        self.enable_fat_tbp = self.config.get('enable_fat_tbp', False)
        self.enable_preview = self.config.get('enable_preview', True)
        self.ssim_device = self.config.get('ssim_device', 'cpu')

        # Codec availability
        self.available_codecs = self._check_codec_support()

        # Initialize SSIM algorithm strategy
        self._ssim_algorithm = None
        self._init_ssim_algorithm()

        print(f"[Compression] Module initialized")
        print(f"[Compression] SSIM Algorithm: {self._ssim_algorithm.get_name() if self._ssim_algorithm else 'None'}")
        print(f"[Compression] FAT-TBP: {'ENABLED' if self.enable_fat_tbp else 'DISABLED'}")
        print(f"[Compression] SSIM Device: {self.ssim_device.upper()}")
        print(f"[Compression] Available codecs: {self.available_codecs}")

    def _init_ssim_algorithm(self) -> None:
        """Instantiate the selected SSIM algorithm via registry."""
        from backend.modules.algorithms.registry import ALGORITHM_REGISTRY
        from backend.modules.algorithms.ssim.ssim_standard import StandardSSIM
        from backend.modules.algorithms.ssim.ms_ssim import MultiScaleSSIM

        # Ensure algorithms are registered
        if not ALGORITHM_REGISTRY.list_algorithms("ssim"):
            ALGORITHM_REGISTRY.register("ssim", "ssim", StandardSSIM)
            ALGORITHM_REGISTRY.register("ssim", "ms_ssim", MultiScaleSSIM)

        algo_name = self.config.get('ssim_algorithm', 'ssim')
        logger.info(f"[Compression] Using SSIM algorithm: {algo_name}")
        self._ssim_algorithm = ALGORITHM_REGISTRY.create("ssim", algo_name, self.config)

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            logging.warning(f"Config file not found: {config_path}. Using defaults.")
            return self._default_config()

    def _default_config(self) -> Dict[str, Any]:
        return {
            'temp_dir': 'temp/compressed',
            'enable_fat_tbp': False,
            'enable_preview': True,
            'ssim_device': 'cpu',
            'ssim_algorithm': 'ssim',
            'auto_cleanup': True,
            'cleanup_interval_hours': 24,
            'preview_max_dimension': 1920,
            'ssim_multichannel': True,
            'ssim_data_range': 255,
            'compression_quality_bounds': {'min': 1, 'max': 100},
            'supported_formats': ['jpg', 'jpeg', 'png', 'heic'],
            'default_codec': 'jpeg',
            'fat_tbp_settings': {
                'tier1_quality': 20,
                'tier2_quality': 80,
                'progressive_enable': True
            }
        }

    def _setup_logger(self) -> logging.Logger:
        log = logging.getLogger('CompressionModule')
        log.setLevel(logging.INFO)
        if not log.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            log.addHandler(handler)
        return log

    def _check_codec_support(self) -> List[str]:
        codecs = ['jpeg', 'png']
        if HEIC_SUPPORT:
            codecs.append('heic')
        return codecs

    # ── Main Compression (UNCHANGED logic, uses SSIM strategy) ──────

    def compress(
        self,
        original_image: np.ndarray,
        decision_output: Dict[str, Any],
        detection_output: Dict[str, Any],
        output_format: Optional[str] = None
    ) -> CompressionResult:
        start_time = time.time()
        print("[Compression] Starting compression...")

        try:
            self._validate_compression_input(decision_output, detection_output)

            region_params = decision_output['region_parameters']
            codec_selection = decision_output['codec_selection']
            codec = output_format or codec_selection['codec']

            if codec not in self.available_codecs:
                raise ValueError(f"Codec '{codec}' not available. Available: {self.available_codecs}")

            print(f"[Compression] Using codec: {codec}")
            print(f"[Compression] Processing {len(region_params)} regions")

            compressed_image = self._compress_regions(
                original_image, region_params,
                detection_output['roi_regions'],
                detection_output.get('background_region'),
                codec_selection
            )

            print("[Compression] Encoding image...")
            encode_settings = dict(codec_selection.get('codec_settings', {}))
            region_qualities = [p.get('quality', 75) for p in region_params]

            # Use the highest quality among ALL regions (ROI and RONI) as the
            # final encode quality. The per-region compression has already
            # applied different quality levels to ROI vs RONI pixels in
            # _compress_regions(), so the final encode must preserve the
            # highest-fidelity region without additional degradation.
            final_encode_quality = max(region_qualities) if region_qualities else 75
            final_encode_quality = max(1, final_encode_quality)
            print(f"[Compression] Final encode quality: {final_encode_quality} "
                  f"(max of {len(region_params)} regions)")

            encode_settings['quality'] = final_encode_quality
            compressed_data = self._encode_image(compressed_image, codec, encode_settings)

            # ── SSIM via strategy ──
            print(f"[Compression] Computing {self._ssim_algorithm.get_name()}...")
            ssim_start = time.time()
            overall_ssim = self._ssim_algorithm.compute(original_image, compressed_image)
            ssim_time = (time.time() - ssim_start) * 1000
            print(f"[Compression] {self._ssim_algorithm.get_name()} computed in {ssim_time:.2f}ms")

            ssim_metrics = SSIMMetrics(
                overall=overall_ssim,
                per_region={},
                min=overall_ssim,
                max=overall_ssim,
                mean=overall_ssim,
                std=0.0,
                median=overall_ssim,
                timestamp=datetime.now().isoformat()
            )

            original_size = original_image.nbytes
            compressed_size = len(compressed_data)
            compression_ratio = compressed_size / original_size

            processing_time = (time.time() - start_time) * 1000

            print(f"[Compression] Complete in {processing_time:.2f}ms")
            print(f"[Compression] Size: {original_size} → {compressed_size} bytes ({compression_ratio:.1%})")
            print(f"[Compression] {self._ssim_algorithm.get_name()}: {overall_ssim:.3f}")

            return CompressionResult(
                compressed_data=compressed_data,
                file_size_bytes=compressed_size,
                codec_used=codec,
                quality_used=codec_selection.get('global_quality', 75),
                actual_compression_ratio=compression_ratio,
                ssim_metrics=ssim_metrics,
                processing_time_ms=processing_time,
                regions_compressed=len(region_params),
                success=True,
                metadata={
                    'original_size': original_size,
                    'size_reduction_percent': (1 - compression_ratio) * 100,
                    'timestamp': datetime.now().isoformat(),
                    'ssim_computation_ms': ssim_time,
                    'ssim_algorithm': self._ssim_algorithm.get_name(),
                }
            )

        except Exception as e:
            self.logger.error(f"Compression failed: {str(e)}")
            processing_time = (time.time() - start_time) * 1000
            return CompressionResult(
                compressed_data=b'',
                file_size_bytes=0,
                codec_used='',
                quality_used=0,
                actual_compression_ratio=0.0,
                ssim_metrics=SSIMMetrics(0, {}, 0, 0, 0, 0, 0, datetime.now().isoformat()),
                processing_time_ms=processing_time,
                regions_compressed=0,
                success=False,
                error_message=str(e)
            )

    # ── Region Compression (UNCHANGED) ──────────────────────────────

    def _compress_regions(
        self, image, region_params, roi_regions, background_region, codec_selection
    ) -> np.ndarray:
        h, w = image.shape[:2]
        quality_map = np.zeros((h, w), dtype=np.float32)

        for region in roi_regions:
            region_id = region['region_id']
            mask = np.array(region['mask'], dtype=bool)
            params = next((p for p in region_params if p['region_id'] == region_id), None)
            if params:
                quality_map[mask > 0] = params['quality']

        if background_region:
            bg_mask = np.array(background_region['mask'], dtype=bool)
            bg_params = next(
                (p for p in region_params if p['region_id'] == background_region['region_id']),
                None
            )
            if bg_params:
                quality_map[bg_mask > 0] = bg_params['quality']

        return self._apply_quality_based_compression(image, quality_map)

    def _apply_quality_based_compression(self, image, quality_map) -> np.ndarray:
        q = quality_map.astype(np.float32)
        positive = q[q > 0]
        if positive.size == 0:
            return image.copy()

        mean_q = float(np.mean(positive))
        q[q <= 0] = mean_q

        result = image.copy()
        quality_int_map = np.clip(np.round(q).astype(int), 1, 100)
        unique_qualities = np.unique(quality_int_map)

        for qval in unique_qualities:
            if qval >= 100:
                continue
            mask = quality_int_map == qval
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            buf = io.BytesIO()
            pil_img.save(buf, format='JPEG', quality=max(1, int(qval)))
            buf.seek(0)
            degraded = cv2.cvtColor(np.array(Image.open(buf)), cv2.COLOR_RGB2BGR)
            result[mask] = degraded[mask]

        return result

    # ── Encoding (UNCHANGED) ────────────────────────────────────────

    def _encode_image(self, image, codec, codec_settings) -> bytes:
        if len(image.shape) == 2:
            pil_image = Image.fromarray(image, mode='L')
        elif image.shape[2] == 3:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif image.shape[2] == 4:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

        buffer = io.BytesIO()

        if codec in ('jpeg', 'jpg'):
            pil_image.save(
                buffer, format='JPEG',
                quality=codec_settings.get('quality', 75),
                optimize=codec_settings.get('optimize', True),
                progressive=codec_settings.get('progressive', True),
                subsampling=self._get_jpeg_subsampling(codec_settings.get('subsampling', '4:2:0'))
            )
        elif codec == 'png':
            pil_image.save(
                buffer, format='PNG',
                compress_level=codec_settings.get('compression', 6),
                optimize=codec_settings.get('optimize', True)
            )
        elif codec == 'heic' and HEIC_SUPPORT:
            heif_file = pillow_heif.from_pillow(pil_image)
            heif_file.save(buffer, quality=codec_settings.get('quality', 85))
        else:
            raise ValueError(f"Unsupported codec: {codec}")

        return buffer.getvalue()

    def _get_jpeg_subsampling(self, subsampling_str: str) -> int:
        subsampling_map = {'4:4:4': 0, '4:2:2': 1, '4:2:0': 2, '4:1:1': 2}
        return subsampling_map.get(subsampling_str, 2)

    # ── Preview & FAT-TBP (UNCHANGED) ──────────────────────────────

    def generate_preview(self, original_image, compression_result, include_side_by_side=True):
        if not self.enable_preview:
            raise RuntimeError("Preview generation is disabled")

        print("[Compression] Generating preview...")
        compressed_image = self._decode_image(compression_result.compressed_data)
        original_preview = self._resize_for_preview(original_image)
        compressed_preview = self._resize_for_preview(compressed_image)
        original_bytes = self._encode_preview(original_preview, 'jpeg', 95)
        compressed_bytes = self._encode_preview(compressed_preview, 'jpeg', 90)

        side_by_side = b''
        if include_side_by_side:
            side_by_side = self._create_side_by_side(
                original_preview, compressed_preview, compression_result.ssim_metrics
            )

        enhancement_data = None
        if self.enable_fat_tbp and FAT_TBP_SUPPORT:
            print("[Compression] Generating FAT-TBP tiers...")
            enhancement_data = self._generate_fat_tbp_preview(compressed_image)

        stats = {
            'original_size': original_image.nbytes,
            'compressed_size': compression_result.file_size_bytes,
            'compression_ratio': compression_result.actual_compression_ratio,
            'size_reduction_percent': (1 - compression_result.actual_compression_ratio) * 100,
            'codec': compression_result.codec_used,
            'quality': compression_result.quality_used,
            'ssim_overall': compression_result.ssim_metrics.overall,
            'ssim_min': compression_result.ssim_metrics.min,
            'ssim_max': compression_result.ssim_metrics.max
        }

        return PreviewData(
            preview_image=compressed_bytes,
            original_image=original_bytes,
            ssim_before=1.0,
            ssim_after=compression_result.ssim_metrics.overall,
            side_by_side_preview=side_by_side,
            compression_stats=stats,
            enhancement_data=enhancement_data
        )

    def _generate_fat_tbp_preview(self, image):
        settings = self.config.get('fat_tbp_settings', {})
        tier1_quality = settings.get('tier1_quality', 20)
        tier1_data = self._encode_image(image, 'jpeg', {'quality': tier1_quality})
        tier2_quality = settings.get('tier2_quality', 80)
        tier2_data = self._encode_image(image, 'jpeg', {'quality': tier2_quality})
        print(f"[Compression] FAT-TBP Tier 1: {len(tier1_data)} bytes @ Q{tier1_quality}")
        print(f"[Compression] FAT-TBP Tier 2: {len(tier2_data)} bytes @ Q{tier2_quality}")
        return {
            'tier1': {'data': tier1_data, 'size': len(tier1_data), 'quality': tier1_quality},
            'tier2': {'data': tier2_data, 'size': len(tier2_data), 'quality': tier2_quality},
            'progressive': settings.get('progressive_enable', True)
        }

    def _decode_image(self, image_data):
        image = Image.open(io.BytesIO(image_data))
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _resize_for_preview(self, image):
        max_dim = self.config.get('preview_max_dimension', 1920)
        h, w = image.shape[:2]
        if max(h, w) <= max_dim:
            return image
        scale = max_dim / max(h, w)
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def _encode_preview(self, image, fmt, quality):
        return self._encode_image(image, fmt, {'quality': quality})

    def _create_side_by_side(self, original, compressed, ssim_metrics):
        h, w = original.shape[:2]
        canvas = np.zeros((h, w * 2 + 20, 3), dtype=np.uint8)
        canvas.fill(255)
        canvas[:h, :w] = original
        canvas[:h, w+20:w*2+20] = compressed
        cv2.putText(canvas, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.putText(canvas, f'Compressed (SSIM: {ssim_metrics.overall:.3f})',
                    (w + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        return self._encode_preview(canvas, 'jpeg', 90)

    def refine_from_feedback(self, original_image, previous_result, decision_output, detection_output, user_feedback):
        self.logger.info(f"Refining compression with user feedback: {user_feedback}")
        return self.compress(original_image, decision_output, detection_output)

    def _validate_compression_input(self, decision_output, detection_output):
        for field in ['region_parameters', 'codec_selection']:
            if field not in decision_output:
                raise ValueError(f"Missing required field in decision_output: {field}")
        for field in ['roi_regions']:
            if field not in detection_output:
                raise ValueError(f"Missing required field in detection_output: {field}")

    def export_to_dict(self, result: CompressionResult) -> Dict[str, Any]:
        return {
            'file_size_bytes': result.file_size_bytes,
            'codec_used': result.codec_used,
            'quality_used': result.quality_used,
            'actual_compression_ratio': result.actual_compression_ratio,
            'ssim_metrics': {
                'overall': result.ssim_metrics.overall,
                'per_region': result.ssim_metrics.per_region,
                'min': result.ssim_metrics.min,
                'max': result.ssim_metrics.max,
                'mean': result.ssim_metrics.mean,
                'std': result.ssim_metrics.std,
                'median': result.ssim_metrics.median,
                'timestamp': result.ssim_metrics.timestamp
            },
            'processing_time_ms': result.processing_time_ms,
            'regions_compressed': result.regions_compressed,
            'success': result.success,
            'error_message': result.error_message,
            'metadata': result.metadata
        }

    def save_compressed_image(self, result, output_path):
        if not result.success:
            raise RuntimeError(f"Cannot save failed compression: {result.error_message}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(result.compressed_data)
        self.logger.info(f"Compressed image saved to: {output_path}")
        return str(output_path.absolute())

    def cleanup_temp_files(self, max_age_hours=24):
        if not self.config.get('auto_cleanup', True):
            return
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600
        for file_path in self.temp_dir.glob('*'):
            if file_path.is_file():
                file_age = current_time - file_path.stat().st_mtime
                if file_age > max_age_seconds:
                    file_path.unlink()
                    self.logger.debug(f"Cleaned up temp file: {file_path}")