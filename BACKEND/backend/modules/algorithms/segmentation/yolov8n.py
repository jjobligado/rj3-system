"""
YOLOv8n Segmentation Algorithm — Concrete Strategy

Uses Ultralytics YOLOv8n-seg model for instance segmentation.
Shares the same interface and output format as YOLOv11n.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_dilation
from ultralytics import YOLO

from ..base_segmentation_imports import (
    BoundingBox,
    DetectedObject,
    DetectionOutput,
    ROIRegion,
)
from .base import BaseSegmentationAlgorithm

logger = logging.getLogger(__name__)


class YOLOv8nSegmentation(BaseSegmentationAlgorithm):
    """YOLOv8n-seg instance segmentation algorithm."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.model: Optional[YOLO] = None
        self.load_model()

    # ── Model Loading ───────────────────────────────────────────────

    def load_model(self) -> None:
        model_path = self.config.get("model_path", "models/yolov8n-seg.pt")
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"YOLOv8n-seg model not found at {model_path}. "
                f"Run 'python scripts/setup_models.py' to download it."
            )
        logger.info(f"[YOLOv8n] Loading model from {model_path}")
        self.model = YOLO(model_path)

    # ── Detection ───────────────────────────────────────────────────

    def detect(self, input_data: Dict[str, Any]) -> DetectionOutput:
        start_time = datetime.now()
        logger.info("[YOLOv8n] Starting detection...")

        image = input_data["image_array"]
        metadata = input_data["metadata"]
        h, w = metadata["height"], metadata["width"]

        # Run YOLO inference
        logger.info("[YOLOv8n] Running YOLO inference...")
        results = self.model(
            image,
            conf=self.config.get("confidence_threshold", 0.25),
            iou=self.config.get("iou_threshold", 0.45),
            verbose=False,
        )

        # Parse detections
        detected_objects = self._parse_results(results, h, w)
        logger.info(f"[YOLOv8n] Detected {len(detected_objects)} objects")

        # Build ROI regions
        roi_regions = self._build_roi_regions(detected_objects, image, h, w)

        # Merge overlapping
        if self.config.get("merge_overlapping_regions", True):
            roi_regions = self._merge_overlapping_regions(
                roi_regions, self.config.get("overlap_threshold", 0.5)
            )

        # Background region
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
            edge_complexity=self._compute_edge_complexity(image, background_mask),
            color_variance=self._compute_color_variance(image, background_mask),
            metadata={},
        )

        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        logger.info(f"[YOLOv8n] Complete in {processing_time:.2f}ms")

        detection_metadata = {
            "num_objects_detected": len(detected_objects),
            "num_roi_regions": len(roi_regions),
            "total_roi_coverage": sum(r.area_percentage for r in roi_regions),
            "background_coverage": background_region.area_percentage,
            "detection_classes": list(set(obj.class_name for obj in detected_objects)),
            "average_confidence": float(
                np.mean([obj.confidence for obj in detected_objects])
            )
            if detected_objects
            else 0.0,
            "image_hash": metadata["image_hash"],
        }

        return DetectionOutput(
            roi_regions=roi_regions,
            detection_metadata=detection_metadata,
            background_region=background_region,
            processing_time_ms=processing_time,
            model_used=f"YOLOv8n ({self.config.get('model_path', 'models/yolov8n-seg.pt')})",
            enhancement_applied=False,
            timestamp=datetime.now().isoformat(),
        )

    # ── Capabilities ────────────────────────────────────────────────

    def supports_masks(self) -> bool:
        return True

    def supports_quadtree(self) -> bool:
        return True

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": "YOLOv8n-seg",
            "path": self.config.get("model_path", "models/yolov8n-seg.pt"),
            "type": "yolo",
            "variant": "v8n",
        }

    @staticmethod
    def get_tunable_parameters() -> List[Dict[str, Any]]:
        return [
            {
                "name": "confidence_threshold",
                "type": "float",
                "default": 0.25,
                "label": "Confidence threshold",
                "min": 0.01,
                "max": 1.0,
            },
            {
                "name": "iou_threshold",
                "type": "float",
                "default": 0.45,
                "label": "IoU threshold",
                "min": 0.01,
                "max": 1.0,
            },
        ]

    # ── Internal Helpers (identical to YOLOv11n) ────────────────────

    def _parse_results(self, results, h: int, w: int) -> List[DetectedObject]:
        detected_objects: List[DetectedObject] = []
        for result in results:
            boxes = result.boxes
            masks = result.masks if hasattr(result, "masks") else None

            for i, box in enumerate(boxes):
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxyn[0].cpu().numpy()
                bbox = BoundingBox(float(x1), float(y1), float(x2), float(y2))

                mask = None
                if masks is not None:
                    mask = masks.data[i].cpu().numpy()

                if mask is not None:
                    area_pixels = int(np.sum(mask))
                else:
                    px1, py1, px2, py2 = bbox.to_pixels(w, h)
                    area_pixels = (px2 - px1) * (py2 - py1)

                area_percentage = area_pixels / (h * w)
                importance = self._get_importance_weight(class_name) * confidence

                detected_objects.append(
                    DetectedObject(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=bbox,
                        mask=mask,
                        area_pixels=area_pixels,
                        area_percentage=area_percentage,
                        importance_score=importance,
                    )
                )
        return detected_objects

    def _get_importance_weight(self, class_name: str) -> float:
        weights = self.config.get(
            "importance_weights",
            {"person": 1.0, "face": 1.0, "car": 0.8, "animal": 0.9, "default": 0.7},
        )
        return weights.get(class_name.lower(), weights.get("default", 0.7))

    def _build_roi_regions(
        self,
        detected_objects: List[DetectedObject],
        image: np.ndarray,
        h: int,
        w: int,
    ) -> List[ROIRegion]:
        roi_regions: List[ROIRegion] = []
        for idx, obj in enumerate(detected_objects):
            if obj.mask is not None:
                mask = cv2.resize(obj.mask.astype(np.uint8), (w, h))
                mask = mask > 0.5
            else:
                mask = np.zeros((h, w), dtype=bool)
                x1, y1, x2, y2 = obj.bbox.to_pixels(w, h)
                mask[y1:y2, x1:x2] = True

            padding = self.config.get("background_padding", 0)
            if padding > 0:
                mask = binary_dilation(mask, iterations=padding)

            edge_complexity = self._compute_edge_complexity(image, mask)
            color_variance = self._compute_color_variance(image, mask)

            roi_regions.append(
                ROIRegion(
                    region_id=f"obj_{idx}",
                    region_type="object",
                    bbox=obj.bbox,
                    mask=mask,
                    importance_score=obj.importance_score,
                    detected_objects=[obj],
                    area_pixels=obj.area_pixels,
                    area_percentage=obj.area_percentage,
                    edge_complexity=edge_complexity,
                    color_variance=color_variance,
                    metadata={"class": obj.class_name, "confidence": obj.confidence},
                )
            )
        return roi_regions

    def _merge_overlapping_regions(
        self, regions: List[ROIRegion], threshold: float
    ) -> List[ROIRegion]:
        merged: List[ROIRegion] = []
        used: set = set()
        for i, region1 in enumerate(regions):
            if i in used:
                continue
            merged_mask = region1.mask.copy()
            merged_objects = region1.detected_objects.copy()
            merged_importance = region1.importance_score
            for j, region2 in enumerate(regions[i + 1 :], i + 1):
                if j in used:
                    continue
                overlap = np.logical_and(region1.mask, region2.mask)
                overlap_ratio = np.sum(overlap) / max(
                    min(np.sum(region1.mask), np.sum(region2.mask)), 1
                )
                if overlap_ratio > threshold:
                    merged_mask = np.logical_or(merged_mask, region2.mask)
                    merged_objects.extend(region2.detected_objects)
                    merged_importance = max(merged_importance, region2.importance_score)
                    used.add(j)
            ys, xs = np.where(merged_mask)
            if len(ys) > 0:
                h, w = merged_mask.shape
                bbox = BoundingBox(
                    x_min=float(xs.min()) / w,
                    y_min=float(ys.min()) / h,
                    x_max=float(xs.max()) / w,
                    y_max=float(ys.max()) / h,
                )
                merged.append(
                    ROIRegion(
                        region_id=f"merged_{i}",
                        region_type="object",
                        bbox=bbox,
                        mask=merged_mask,
                        importance_score=merged_importance,
                        detected_objects=merged_objects,
                        area_pixels=int(np.sum(merged_mask)),
                        area_percentage=float(np.sum(merged_mask)) / (h * w),
                        edge_complexity=0.0,
                        color_variance=0.0,
                        metadata={"merged": True},
                    )
                )
        return merged

    @staticmethod
    def _compute_edge_complexity(image: np.ndarray, mask: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        masked_edges = edges[mask > 0]
        return float(np.mean(masked_edges) / 255.0) if len(masked_edges) > 0 else 0.0

    @staticmethod
    def _compute_color_variance(image: np.ndarray, mask: np.ndarray) -> float:
        masked_pixels = image[mask > 0]
        if len(masked_pixels) == 0:
            return 0.0
        variance = np.mean([np.var(masked_pixels[:, i]) for i in range(3)])
        return min(variance / 10000.0, 1.0)
