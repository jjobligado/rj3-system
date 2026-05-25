"""
Detection/Segmentation Module for ROI Image Compression System

Module 2 in the 4-module pipeline (Input → Detection → Decision → Compression).

This module is an **orchestrator** — it delegates the actual segmentation work
to a swappable algorithm strategy (YOLOv11n, YOLOv8n, etc.) selected via config.
It also manages the optional AIW-QS (QuadTree) enhancement when compatible.

The public API (detect(), export_to_dict()) is unchanged from the original.
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib
import yaml
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Data Classes (UNCHANGED — same as original)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    """Normalized bounding box coordinates [0-1]"""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def to_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        return (
            int(self.x_min * width),
            int(self.y_min * height),
            int(self.x_max * width),
            int(self.y_max * height)
        )


@dataclass
class DetectedObject:
    """Single detected object with metadata"""
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    mask: Optional[np.ndarray] = None
    area_pixels: int = 0
    area_percentage: float = 0.0
    importance_score: float = 1.0


@dataclass
class ROIRegion:
    """Region of Interest with compression metadata"""
    region_id: str
    region_type: str
    bbox: BoundingBox
    mask: np.ndarray
    importance_score: float
    detected_objects: List[DetectedObject]
    area_pixels: int
    area_percentage: float
    edge_complexity: float
    color_variance: float
    metadata: Dict[str, Any]


@dataclass
class DetectionOutput:
    """Standardized output from Detection Module"""
    roi_regions: List[ROIRegion]
    detection_metadata: Dict[str, Any]
    background_region: ROIRegion
    processing_time_ms: float
    model_used: str
    enhancement_applied: bool
    timestamp: str

    def get_combined_subject_mask(self) -> np.ndarray:
        if not self.roi_regions:
            return np.zeros_like(self.background_region.mask, dtype=bool)
        combined_mask = self.roi_regions[0].mask.copy()
        for region in self.roi_regions[1:]:
            combined_mask = np.logical_or(combined_mask, region.mask)
        return combined_mask


# ──────────────────────────────────────────────────────────────────────
# Adaptive Quadtree Segmentation (UNCHANGED — optional enhancement)
# ──────────────────────────────────────────────────────────────────────

class AdaptiveQuadtreeSegmentation:
    """
    Adaptive Importance-Weighted Quadtree Segmentation (AIW-QS)

    Recursively subdivides image regions based on importance scores
    and complexity metrics to create adaptive ROI segmentation.
    """

    def __init__(self, min_size: int = 32, max_depth: int = 6,
                 complexity_threshold: float = 0.3):
        self.min_size = min_size
        self.max_depth = max_depth
        self.complexity_threshold = complexity_threshold

    def compute_complexity(self, image_region: np.ndarray) -> float:
        gray = cv2.cvtColor(image_region, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.mean(edges) / 255.0
        color_var = np.mean([np.var(image_region[:, :, i]) for i in range(3)])
        color_var_norm = min(color_var / 10000.0, 1.0)
        return (edge_density + color_var_norm) / 2.0

    def subdivide(self, image: np.ndarray, importance_map: np.ndarray,
                  x: int, y: int, width: int, height: int,
                  depth: int = 0) -> List[Dict]:
        cells = []
        region = image[y:y+height, x:x+width]
        imp_region = importance_map[y:y+height, x:x+width]
        complexity = self.compute_complexity(region)
        importance = np.mean(imp_region)

        should_subdivide = (
            depth < self.max_depth and
            min(width, height) > self.min_size and
            (complexity > self.complexity_threshold or importance > 0.5)
        )

        if not should_subdivide:
            cells.append({
                'bbox': (x, y, x + width, y + height),
                'importance': float(importance),
                'complexity': float(complexity),
                'depth': depth
            })
        else:
            half_w, half_h = width // 2, height // 2
            cells.extend(self.subdivide(image, importance_map, x, y,
                                       half_w, half_h, depth + 1))
            cells.extend(self.subdivide(image, importance_map, x + half_w, y,
                                       width - half_w, half_h, depth + 1))
            cells.extend(self.subdivide(image, importance_map, x, y + half_h,
                                       half_w, height - half_h, depth + 1))
            cells.extend(self.subdivide(image, importance_map, x + half_w, y + half_h,
                                       width - half_w, height - half_h, depth + 1))
        return cells

    def segment(self, image: np.ndarray, importance_map: np.ndarray) -> List[Dict]:
        h, w = image.shape[:2]
        return self.subdivide(image, importance_map, 0, 0, w, h)


# ──────────────────────────────────────────────────────────────────────
# Detection Module — Orchestrator
# ──────────────────────────────────────────────────────────────────────

class DetectionModule:
    """
    Detection/Segmentation Module (Orchestrator)

    Delegates actual detection to a swappable segmentation algorithm
    selected via config.  Manages optional AIW-QS enhancement.

    Public API is identical to the original module.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self._algorithm = None
        self.quadtree = None

        # ── Select and load segmentation algorithm ──
        self._init_algorithm()

        # ── Optional: AIW-QS ──
        if self.config.get('enable_aiw_qs', False):
            algo_info = self._algorithm.get_model_info() if self._algorithm else {}
            if self._algorithm and self._algorithm.supports_quadtree():
                logger.info("[Detection] AIW-QS enabled")
                self.quadtree = AdaptiveQuadtreeSegmentation(
                    min_size=self.config.get('aiw_qs_min_size', 32),
                    max_depth=self.config.get('aiw_qs_max_depth', 6),
                    complexity_threshold=self.config.get('aiw_qs_complexity_threshold', 0.3)
                )
            else:
                logger.warning(
                    f"[Detection] AIW-QS requested but algorithm "
                    f"'{self.config.get('segmentation_algorithm', '?')}' "
                    f"does not support it. Disabled."
                )
        else:
            logger.info("[Detection] AIW-QS disabled")

    def _load_config(self, config_path: Optional[str]) -> Dict:
        default_config = {
            'segmentation_algorithm': 'yolov11n',
            'model_path': 'models/yolov11n-seg.pt',
            'confidence_threshold': 0.25,
            'iou_threshold': 0.45,
            'enable_aiw_qs': False,
            'aiw_qs_min_size': 32,
            'aiw_qs_max_depth': 6,
            'aiw_qs_complexity_threshold': 0.3,
            'importance_weights': {
                'person': 1.0, 'face': 1.0,
                'car': 0.8, 'animal': 0.9, 'default': 0.7
            },
            'merge_overlapping_regions': True,
            'overlap_threshold': 0.5,
            'background_padding': 0,
        }

        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                default_config.update(user_config)

        return default_config

    def _init_algorithm(self) -> None:
        """Instantiate the selected segmentation algorithm via registry."""
        from backend.modules.algorithms.registry import ALGORITHM_REGISTRY
        from backend.modules.algorithms.segmentation.yolov11n import YOLOv11nSegmentation
        from backend.modules.algorithms.segmentation.yolov8n import YOLOv8nSegmentation

        # Ensure algorithms are registered
        if not ALGORITHM_REGISTRY.list_algorithms("segmentation"):
            ALGORITHM_REGISTRY.register("segmentation", "yolov11n", YOLOv11nSegmentation)
            ALGORITHM_REGISTRY.register("segmentation", "yolov8n", YOLOv8nSegmentation)

        algo_name = self.config.get('segmentation_algorithm', 'yolov11n')

        # Resolve model path for the selected algorithm
        model_path_map = {
            'yolov11n': 'models/yolov11n-seg.pt',
            'yolov8n': 'models/yolov8n-seg.pt',
        }
        if 'model_path' not in self.config or self.config['model_path'] == model_path_map.get(
            'yolov11n' if algo_name != 'yolov8n' else 'yolov8n'
        ):
            self.config['model_path'] = model_path_map.get(algo_name, self.config.get('model_path', ''))

        logger.info(f"[Detection] Using segmentation algorithm: {algo_name}")
        self._algorithm = ALGORITHM_REGISTRY.create("segmentation", algo_name, self.config)

    def detect(self, input_data: Dict) -> DetectionOutput:
        """
        Main detection pipeline — delegates to active algorithm.

        Args:
            input_data: Standardized input from Input Module

        Returns:
            DetectionOutput with ROI regions and metadata
        """
        # Delegate to strategy
        det_output = self._algorithm.detect(input_data)

        # Apply AIW-QS enhancement if enabled and compatible
        if self.config.get('enable_aiw_qs', False) and self.quadtree is not None:
            det_output = self._apply_quadtree_enhancement(det_output, input_data)

        return det_output

    def _apply_quadtree_enhancement(
        self, det_output: DetectionOutput, input_data: Dict
    ) -> DetectionOutput:
        """Apply AIW-QS on top of the detection output."""
        image = input_data['image_array']
        h, w = input_data['metadata']['height'], input_data['metadata']['width']

        logger.info("[Detection] Applying AIW-QS enhancement...")

        # Build importance map from detected objects
        importance_map = np.zeros((h, w), dtype=np.float32)
        for region in det_output.roi_regions:
            for obj in region.detected_objects:
                if obj.mask is not None:
                    mask = cv2.resize(obj.mask.astype(np.uint8), (w, h))
                    importance_map = np.maximum(importance_map, mask * obj.importance_score)
                else:
                    x1, y1, x2, y2 = obj.bbox.to_pixels(w, h)
                    importance_map[y1:y2, x1:x2] = np.maximum(
                        importance_map[y1:y2, x1:x2], obj.importance_score
                    )
        importance_map = cv2.GaussianBlur(importance_map, (15, 15), 0)

        quadtree_cells = self.quadtree.segment(image, importance_map)
        logger.info(f"[Detection] AIW-QS generated {len(quadtree_cells)} cells")

        roi_regions = list(det_output.roi_regions)

        for idx, cell in enumerate(quadtree_cells):
            x1, y1, x2, y2 = cell['bbox']
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True

            overlap = any(
                np.sum(np.logical_and(mask, r.mask)) > 0.8 * np.sum(mask)
                for r in roi_regions
            )
            if overlap:
                continue

            roi_regions.append(ROIRegion(
                region_id=f"quad_{idx}",
                region_type="quadtree_cell",
                bbox=BoundingBox(
                    x_min=float(x1) / w, y_min=float(y1) / h,
                    x_max=float(x2) / w, y_max=float(y2) / h
                ),
                mask=mask,
                importance_score=cell['importance'],
                detected_objects=[],
                area_pixels=int(np.sum(mask)),
                area_percentage=float(np.sum(mask)) / (h * w),
                edge_complexity=cell['complexity'],
                color_variance=0.0,
                metadata={'depth': cell['depth']}
            ))

        # Rebuild background
        background_mask = np.ones((h, w), dtype=bool)
        for region in roi_regions:
            background_mask = np.logical_and(background_mask, ~region.mask)

        background_region = ROIRegion(
            region_id="background",
            region_type="background",
            bbox=BoundingBox(0.0, 0.0, 1.0, 1.0),
            mask=background_mask,
            importance_score=0.0,
            detected_objects=[],
            area_pixels=int(np.sum(background_mask)),
            area_percentage=float(np.sum(background_mask)) / (h * w),
            edge_complexity=0.0,
            color_variance=0.0,
            metadata={}
        )

        logger.info(f"[Detection] Total ROI regions after AIW-QS: {len(roi_regions)}")

        # Update detection metadata
        meta = dict(det_output.detection_metadata)
        meta['num_roi_regions'] = len(roi_regions)
        meta['total_roi_coverage'] = sum(r.area_percentage for r in roi_regions)
        meta['background_coverage'] = background_region.area_percentage

        return DetectionOutput(
            roi_regions=roi_regions,
            detection_metadata=meta,
            background_region=background_region,
            processing_time_ms=det_output.processing_time_ms,
            model_used=det_output.model_used,
            enhancement_applied=True,
            timestamp=det_output.timestamp,
        )

    def export_to_dict(self, output: DetectionOutput) -> Dict:
        """Export DetectionOutput to JSON-serializable dictionary (UNCHANGED)."""
        return {
            'roi_regions': [
                {
                    'region_id': r.region_id,
                    'region_type': r.region_type,
                    'bbox': asdict(r.bbox),
                    'mask': r.mask.tolist(),
                    'importance_score': r.importance_score,
                    'detected_objects': [
                        {
                            'class_id': obj.class_id,
                            'class_name': obj.class_name,
                            'confidence': obj.confidence,
                            'bbox': asdict(obj.bbox),
                            'area_pixels': obj.area_pixels,
                            'area_percentage': obj.area_percentage,
                            'importance_score': obj.importance_score
                        } for obj in r.detected_objects
                    ],
                    'area_pixels': r.area_pixels,
                    'area_percentage': r.area_percentage,
                    'edge_complexity': r.edge_complexity,
                    'color_variance': r.color_variance,
                    'metadata': r.metadata
                } for r in output.roi_regions
            ],
            'background_region': {
                'region_id': output.background_region.region_id,
                'region_type': output.background_region.region_type,
                'bbox': asdict(output.background_region.bbox),
                'mask': output.background_region.mask.tolist(),
                'importance_score': output.background_region.importance_score,
                'area_pixels': output.background_region.area_pixels,
                'area_percentage': output.background_region.area_percentage,
                'edge_complexity': output.background_region.edge_complexity,
                'color_variance': output.background_region.color_variance,
                'metadata': output.background_region.metadata
            },
            'detection_metadata': output.detection_metadata,
            'processing_time_ms': output.processing_time_ms,
            'model_used': output.model_used,
            'enhancement_applied': output.enhancement_applied,
            'timestamp': output.timestamp
        }


# Module validation
def validate_input(input_data: Dict) -> bool:
    required_keys = ['image_array', 'metadata', 'processing_mode']
    required_metadata = ['width', 'height', 'channels', 'original_format',
                        'file_size_bytes', 'color_mode', 'has_alpha',
                        'dpi', 'image_hash']
    if not all(key in input_data for key in required_keys):
        return False
    if not all(key in input_data['metadata'] for key in required_metadata):
        return False
    if input_data['processing_mode'] not in ['server', 'client']:
        return False
    return True