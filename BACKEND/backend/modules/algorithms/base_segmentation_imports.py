"""
Shared data-class imports for segmentation algorithm strategies.

Uses lazy imports to avoid circular dependency between
detection_module.py ↔ algorithms/segmentation/*.py.
"""


def get_detection_classes():
    """Lazily import detection data classes to avoid circular imports."""
    from backend.modules.detection_module import (
        BoundingBox,
        DetectedObject,
        DetectionOutput,
        ROIRegion,
    )
    return BoundingBox, DetectedObject, DetectionOutput, ROIRegion


# For convenience, we re-export the classes at module level.
# These will be loaded when first accessed.
def __getattr__(name):
    classes = {
        "BoundingBox": 0,
        "DetectedObject": 1,
        "DetectionOutput": 2,
        "ROIRegion": 3,
    }
    if name in classes:
        all_classes = get_detection_classes()
        return all_classes[classes[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BoundingBox", "DetectedObject", "DetectionOutput", "ROIRegion"]
