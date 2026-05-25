"""
FastAPI backend server for the Modular ROI Image Compression System.

Pipelines:
- /api/v1/roi-compress       : Full pipeline (Standard)
- /api/v1/roi-compress-lite  : Lightweight pipeline (for PHP Frontend)
- /api/v1/compress-sse       : SSE-streaming pipeline (live progress)
- /api/v1/settings           : Frontend settings (toggle availability)
- /api/v1/abort              : Abort specific request processing
- /api/v1/pause              : Pause specific request
- /api/v1/resume             : Resume specific request
- /api/v1/refine             : Feedback loop
- /api/v1/dashboard          : Live server dashboard data

Multi-User Architecture:
- Per-request abort via request_id → asyncio.Event registry
- asyncio.Semaphore(n) to limit concurrent heavy jobs
- ThreadPoolExecutor for CPU-bound work (ImageMagick, compression, SSIM)
- Frontend owns the queue, backend is a stateless worker pool

Optimized for speed: Modules are loaded ONCE at startup (Singleton Pattern).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import yaml
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.responses import StreamingResponse
from starlette.status import HTTP_429_TOO_MANY_REQUESTS

from backend.modules.input_module import InputModule, ProcessingMode
from backend.modules.detection_module import DetectionModule
from backend.modules.decision_module import DecisionModule
from backend.modules.compression_module import CompressionModule
from backend.modules.imagemagick_utils import (
    estimate_quality,
    get_imagemagick_version,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(name)s] %(message)s'
)
logger = logging.getLogger(__name__)

###############################################################################
# Global app setup
###############################################################################

app = FastAPI(
    title="ROI Compression System Backend",
    version="2.0.0",
    description="Modular ROI-aware image compression backend with multi-user support",
)

# Read allowed origins from system config (default: ["*"] for dev, lock down for production)
def _get_cors_origins() -> list:
    try:
        sys_cfg_path = Path(__file__).parent / "backend" / "config" / "system_config.yaml"
        if sys_cfg_path.exists():
            with sys_cfg_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            origins = cfg.get("cors_origins")
            if origins and isinstance(origins, list):
                return origins
    except Exception:
        pass
    return ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).parent
UPLOAD_DIR = PROJECT_ROOT / "temp" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR = PROJECT_ROOT / "backend" / "config"


###############################################################################
# Multi-User Architecture: Semaphore + ThreadPool + Abort Registry
###############################################################################

# Number of concurrent heavy jobs (configurable via system_config.yaml or env var)
def _get_max_workers() -> int:
    """Read max workers from system config, env var, or default to 2."""
    try:
        sys_cfg_path = CONFIG_DIR / "system_config.yaml"
        if sys_cfg_path.exists():
            with sys_cfg_path.open("r", encoding="utf-8") as f:
                sys_cfg = yaml.safe_load(f) or {}
            return int(sys_cfg.get("max_concurrent_workers", 2))
    except Exception:
        pass
    return int(os.environ.get("ROI_MAX_WORKERS", "2"))

MAX_CONCURRENT_WORKERS = _get_max_workers()

# Semaphore limits concurrent CPU-heavy jobs
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_WORKERS)

# Thread pool for CPU-bound work
_extra_threads = 2
try:
    sys_cfg_path = CONFIG_DIR / "system_config.yaml"
    if sys_cfg_path.exists():
        with sys_cfg_path.open("r", encoding="utf-8") as f:
            _sys_cfg = yaml.safe_load(f) or {}
        _extra_threads = int(_sys_cfg.get("extra_thread_pool", 2))
except Exception:
    pass

_thread_pool = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_WORKERS + _extra_threads,
    thread_name_prefix="roi_worker"
)

# Per-request abort registry: dict[request_id → asyncio.Event]
_abort_registry: Dict[str, asyncio.Event] = {}
_abort_lock = threading.Lock()

# Per-request pause registry: dict[request_id → asyncio.Event]
# Event is SET when running, CLEAR when paused.
_pause_registry: Dict[str, asyncio.Event] = {}
_pause_lock = threading.Lock()

# Live tracking for dashboard
_active_jobs: Dict[str, Dict[str, Any]] = {}
_active_jobs_lock = threading.Lock()
_stats = {
    "total_processed": 0,
    "total_time_ms": 0.0,
    "total_ssim": 0.0,
    "total_reduction": 0.0,
}
_stats_lock = threading.Lock()


def register_request(request_id: str) -> asyncio.Event:
    """Register a new request for abort signaling and pause management."""
    abort_event = asyncio.Event()
    pause_event = asyncio.Event()
    pause_event.set()  # Initialized as Running
    with _abort_lock:
        _abort_registry[request_id] = abort_event
    with _pause_lock:
        _pause_registry[request_id] = pause_event
    return abort_event


def unregister_request(request_id: str):
    """Remove request from registries."""
    with _abort_lock:
        _abort_registry.pop(request_id, None)
    with _pause_lock:
        _pause_registry.pop(request_id, None)


def signal_abort(request_id: str) -> bool:
    """Signal abort for a specific request. Returns True if request was found."""
    # Also resume if paused so it can immediately exit
    resume_request(request_id)
    with _abort_lock:
        event = _abort_registry.get(request_id)
        if event:
            logger.info(f"SIGNALLING ABORT for request_id: {request_id}")
            event.set()
            return True
    return False


def pause_request(request_id: str) -> bool:
    """Pause a specific request. Returns True if found."""
    with _pause_lock:
        event = _pause_registry.get(request_id)
        if event:
            logger.info(f"PAUSING request_id: {request_id}")
            event.clear()  # clear() blocks wait()
            return True
    return False


def resume_request(request_id: str) -> bool:
    """Resume a specific request. Returns True if found."""
    with _pause_lock:
        event = _pause_registry.get(request_id)
        if event:
            logger.info(f"RESUMING request_id: {request_id}")
            event.set()    # set() unblocks wait()
            return True
    return False


def is_request_aborted(request_id: str) -> bool:
    """Check if a specific request has been aborted."""
    with _abort_lock:
        event = _abort_registry.get(request_id)
        if event:
            return event.is_set()
    return False


def track_job_start(request_id: str, filename: str, stage: str = "input"):
    """Track a job as active for dashboard."""
    with _active_jobs_lock:
        _active_jobs[request_id] = {
            "request_id": request_id,
            "filename": filename,
            "stage": stage,
            "started_at": time.time(),
        }


def track_job_stage(request_id: str, stage: str):
    """Update the stage of an active job."""
    with _active_jobs_lock:
        if request_id in _active_jobs:
            _active_jobs[request_id]["stage"] = stage


def track_job_end(request_id: str, ssim: float = 0, reduction: float = 0, time_ms: float = 0, success: bool = True):
    """Mark job as complete, update stats if successful, remove from active."""
    with _active_jobs_lock:
        if request_id not in _active_jobs and success:
            # This job was already ended or aborted, ignore success call
            logger.warning(f"STATS BYPASSED: request_id {request_id[:8]} not in active jobs (success={success})")
            return
        _active_jobs.pop(request_id, None)
    
    if success:
        with _stats_lock:
            _stats["total_processed"] += 1
            _stats["total_time_ms"] += time_ms
            _stats["total_ssim"] += ssim
            _stats["total_reduction"] += reduction
        logger.info(f"STATS UPDATED: +1 processed (total: {_stats['total_processed']})")
    else:
        logger.info(f"STATS SKIPPED: Job {request_id[:8]} was aborted or failed.")


###############################################################################
# Rate Limiting
###############################################################################

RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 30
_rate_limit_store: Dict[str, list[float]] = {}

def rate_limiter(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    history = _rate_limit_store.get(client_ip, [])
    history = [ts for ts in history if now - ts < RATE_LIMIT_WINDOW_SECONDS]
    if len(history) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(status_code=HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded")
    history.append(now)
    _rate_limit_store[client_ip] = history


###############################################################################
# MODULE SINGLETONS (CRITICAL FOR PERFORMANCE)
# These run only once when the server starts, not per request.
###############################################################################

logger.info("Initializing modules... (This may take a few seconds)")
input_module = InputModule(mode=ProcessingMode.SERVER)
detection_module = DetectionModule(config_path=str(PROJECT_ROOT / "backend" / "config" / "detection_config.yaml"))
decision_module = DecisionModule(config_path=str(PROJECT_ROOT / "backend" / "config" / "decision_config.yaml"))
compression_module = CompressionModule(config_path=str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml"))
logger.info("All modules initialized and ready.")
logger.info(f"Multi-user: {MAX_CONCURRENT_WORKERS} concurrent worker slots")

# Try to detect ImageMagick at startup
try:
    _imagemagick_version = get_imagemagick_version()
    logger.info(f"ImageMagick: {_imagemagick_version}")
except Exception as e:
    _imagemagick_version = f"Not found ({e})"
    logger.warning(f"ImageMagick not available: {e}")


###############################################################################
# Config helpers
###############################################################################

def _load_frontend_config() -> Dict[str, Any]:
    path = CONFIG_DIR / "frontend_config.yaml"
    if not path.exists():
        return {"live_analytics_enabled": True}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {"live_analytics_enabled": True}

def _load_detection_config() -> Dict[str, Any]:
    path = CONFIG_DIR / "detection_config.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def _load_compression_config() -> Dict[str, Any]:
    path = CONFIG_DIR / "compression_config.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def _load_decision_config() -> Dict[str, Any]:
    path = CONFIG_DIR / "decision_config.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


###############################################################################
# Helper utilities
###############################################################################

def _bytes_to_base64(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")

def _get_original_size(upload_path: Path) -> int:
    try:
        return upload_path.stat().st_size
    except OSError:
        return 0

def _draw_detection_boxes(image_bgr: np.ndarray, detection_output_obj: Any) -> np.ndarray:
    """Draw green bounding boxes on the original image at full brightness."""
    overlay = image_bgr.copy()
    h, w = image_bgr.shape[:2]

    try:
        for region in detection_output_obj.roi_regions:
            for obj in region.detected_objects:
                x1, y1, x2, y2 = obj.bbox.to_pixels(w, h)
                # Draw green rectangle
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Draw label background
                label = f"{obj.class_name} {obj.confidence:.0%}"
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(overlay, (x1, y1 - label_h - baseline - 4), (x1 + label_w, y1), (0, 255, 0), -1)
                cv2.putText(overlay, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    except Exception:
        pass

    return overlay


def _draw_detection_boxes_from_dict(image_bgr: np.ndarray, det_out_dict: dict) -> np.ndarray:
    """Draw green bounding boxes from a detection dict (used when YOLO object is unavailable, e.g. mask bypass)."""
    overlay = image_bgr.copy()
    h, w = image_bgr.shape[:2]

    try:
        for region in det_out_dict.get('roi_regions', []):
            for obj in region.get('detected_objects', []):
                bbox = obj.get('bbox', {})
                x1 = int(bbox.get('x_min', 0) * w)
                y1 = int(bbox.get('y_min', 0) * h)
                x2 = int(bbox.get('x_max', 0) * w)
                y2 = int(bbox.get('y_max', 0) * h)
                # Draw green rectangle
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Draw label background
                label = f"{obj.get('class_name', '')} {obj.get('confidence', 0):.0%}"
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(overlay, (x1, y1 - label_h - baseline - 4), (x1 + label_w, y1), (0, 255, 0), -1)
                cv2.putText(overlay, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    except Exception:
        pass

    return overlay

def _highlight_subjects_on_bgr(image_bgr: np.ndarray, detection_output_obj: Any) -> np.ndarray:
    """Helper to draw detection visualization for the Lite endpoint"""
    try:
        subject_mask = detection_output_obj.get_combined_subject_mask()
    except AttributeError:
        return image_bgr.copy()

    h, w = image_bgr.shape[:2]
    if subject_mask.shape != (h, w):
        subject_mask = cv2.resize(subject_mask.astype(np.uint8), (w, h)) > 0.5

    overlay = image_bgr.copy()
    overlay[~subject_mask] = (overlay[~subject_mask] * 0.3).astype(np.uint8) 
    return overlay

def _bgr_to_jpeg_base64(image_bgr: np.ndarray, quality: int = 90) -> str:
    success, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return _bytes_to_base64(buf.tobytes()) if success else ""

def _format_bytes(size_bytes: int) -> str:
    """Format bytes to human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def _compute_effective_quality(slider_pct: int, estimated_quality: int) -> int:
    """Compute effective compression quality from slider percentage and ImageMagick estimate.

    The slider value (1-100) represents the percentage of the estimated quality
    to retain.  For example, slider=50 with estimated=85 → floor(0.50 * 85) = 42.

    Always uses floor, except when the result would be < 1: in that case, ceil to 1.
    The minimum effective quality is always 1.
    """
    import math
    raw = (slider_pct / 100.0) * estimated_quality
    if raw < 1:
        return max(1, math.ceil(raw))
    return max(1, math.floor(raw))

def _mask_to_base64_png(mask) -> str:
    """Encode a boolean/binary mask (list or ndarray) as a compact base64 PNG."""
    arr = np.array(mask, dtype=np.uint8)
    if arr.max() <= 1:
        arr = arr * 255
    success, buf = cv2.imencode(".png", arr)
    return _bytes_to_base64(buf.tobytes()) if success else ""

def _regions_for_frontend(roi_regions: list) -> list:
    """Convert roi_regions dict list for frontend: replace raw mask with mask_base64."""
    out = []
    for r in roi_regions:
        entry = {
            'region_id': r['region_id'],
            'region_type': r['region_type'],
            'bbox': r['bbox'],
            'mask_base64': _mask_to_base64_png(r['mask']),
            'importance_score': r['importance_score'],
            'detected_objects': r.get('detected_objects', []),
            'area_pixels': r['area_pixels'],
            'area_percentage': r['area_percentage'],
            'edge_complexity': r.get('edge_complexity', 0),
            'color_variance': r.get('color_variance', 0),
            'metadata': r.get('metadata', {}),
        }
        out.append(entry)
    return out


###############################################################################
# Endpoints
###############################################################################

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backend": "pytorch-optimized",
        "workers": MAX_CONCURRENT_WORKERS,
        "imagemagick": _imagemagick_version,
    }


@app.get("/api/v1/settings")
async def get_settings() -> Dict[str, Any]:
    """Return current toggle availability for AIWQS, FAT-TBP, and live analytics."""
    det_cfg = _load_detection_config()
    comp_cfg = _load_compression_config()
    fe_cfg = _load_frontend_config()
    dec_cfg = _load_decision_config()
    return {
        "aiwqs_available": bool(det_cfg.get("enable_aiw_qs", False)),
        "fat_tbp_available": bool(comp_cfg.get("enable_fat_tbp", False)),
        "live_analytics_enabled": bool(fe_cfg.get("live_analytics_enabled", True)),
        "ssim_target_min": dec_cfg.get("ssim_target_min", 0.90),
        "ssim_target_max": dec_cfg.get("ssim_target_max", 0.95),
        "roi_quality_cap_offset": dec_cfg.get("roi_quality_cap_offset", 10),
        "roni_quality_cap_offset": dec_cfg.get("roni_quality_cap_offset", 20),
        "mask_downscale_factor": float(fe_cfg.get("mask_downscale_factor", 1.0)),
        "algorithms": {
            "segmentation": det_cfg.get("segmentation_algorithm", "yolov11n"),
            "decision": dec_cfg.get("decision_algorithm", "mlp"),
            "ssim": comp_cfg.get("ssim_algorithm", "ssim"),
        },
    }


@app.post("/api/v1/abort")
async def abort_processing(request: Request) -> Dict[str, str]:
    """Abort a specific request by request_id."""
    try:
        body = await request.json()
        request_id = body.get("request_id")
    except Exception:
        request_id = None

    if request_id:
        found = signal_abort(request_id)
        return {"status": "abort_requested" if found else "request_not_found", "request_id": request_id}
    else:
        # Legacy: abort all active requests
        with _abort_lock:
            for event in _abort_registry.values():
                event.set()
        return {"status": "all_aborted"}


@app.post("/api/v1/pause")
async def pause_processing(request: Request) -> Dict[str, str]:
    """Pause a specific request by request_id."""
    try:
        body = await request.json()
        request_id = body.get("request_id")
    except Exception:
        return {"status": "invalid_request"}

    if request_id:
        found = pause_request(request_id)
        return {"status": "paused" if found else "request_not_found", "request_id": request_id}
    return {"status": "request_id_required"}


@app.post("/api/v1/resume")
async def resume_processing(request: Request) -> Dict[str, str]:
    """Resume a specific request by request_id."""
    try:
        body = await request.json()
        request_id = body.get("request_id")
    except Exception:
        return {"status": "invalid_request"}

    if request_id:
        found = resume_request(request_id)
        return {"status": "resumed" if found else "request_not_found", "request_id": request_id}
    return {"status": "request_id_required"}


###############################################################################
# Dashboard Endpoint
###############################################################################

@app.get("/api/v1/dashboard")
async def get_dashboard() -> Dict[str, Any]:
    """Return live server state for the dashboard page."""
    det_cfg = _load_detection_config()
    dec_cfg = _load_decision_config()
    comp_cfg = _load_compression_config()

    with _active_jobs_lock:
        active = list(_active_jobs.values())
    
    with _stats_lock:
        total = _stats["total_processed"]
        avg_time = _stats["total_time_ms"] / total if total > 0 else 0
        avg_ssim = _stats["total_ssim"] / total if total > 0 else 0
        avg_reduction = _stats["total_reduction"] / total if total > 0 else 0

    # Add elapsed time to each active job
    now = time.time()
    for job in active:
        job["elapsed_ms"] = (now - job.get("started_at", now)) * 1000

    # Compute slot usage
    try:
        slots_free = _semaphore._value
    except AttributeError:
        slots_free = MAX_CONCURRENT_WORKERS - len(active)
    slots_active = MAX_CONCURRENT_WORKERS - slots_free

    # Build dynamic algorithm description from config
    seg_algo = det_cfg.get("segmentation_algorithm", "yolov11n").upper()
    dec_algo = dec_cfg.get("decision_algorithm", "mlp").upper()
    ssim_algo = comp_cfg.get("ssim_algorithm", "ssim").upper()
    algorithm_label = f"{seg_algo} Detection + {ssim_algo} (GPU) + {dec_algo}"

    return {
        "system": {
            "algorithm": algorithm_label,
            "algorithms": {
                "segmentation": det_cfg.get("segmentation_algorithm", "yolov11n"),
                "decision": dec_cfg.get("decision_algorithm", "mlp"),
                "ssim": comp_cfg.get("ssim_algorithm", "ssim"),
            },
            "ssim_target_range": f"{dec_cfg.get('ssim_target_min', 0.90)*100:.0f}–{dec_cfg.get('ssim_target_max', 0.95)*100:.0f}%",
            "imagemagick_version": _imagemagick_version,
            "semaphore": {
                "total": MAX_CONCURRENT_WORKERS,
                "active": slots_active,
                "free": slots_free,
            },
        },
        "active_jobs": active,
        "statistics": {
            "total_processed": total,
            "avg_processing_time_ms": round(avg_time, 1),
            "avg_ssim": round(avg_ssim, 4),
            "avg_reduction_percent": round(avg_reduction, 2),
        },
    }


###############################################################################
# SSE Compression Endpoint (Multi-User Aware)
###############################################################################

@app.post("/api/v1/compress-sse")
async def compress_sse(
    file: UploadFile = File(...),
    manual_mode: Optional[str] = Form(None),
    roi_quality: Optional[str] = Form(None),
    bg_quality: Optional[str] = Form(None),
    output_format: Optional[str] = Form(None),
    enable_aiwqs: Optional[str] = Form(None),
    enable_fat_tbp: Optional[str] = Form(None),
    request_id: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    mask_base64: Optional[str] = Form(None),
    skip_detection: Optional[str] = Form(None),
) -> StreamingResponse:
    """SSE-streaming compression pipeline with live progress updates.
    
    Multi-user aware: uses request_id for per-request abort,
    semaphore for concurrency control, and ThreadPoolExecutor
    for non-blocking CPU-bound work.
    """
    # Parse form strings to proper types
    manual_mode_bool = manual_mode == "true" if manual_mode else False
    roi_quality_int = int(roi_quality) if roi_quality else None
    bg_quality_int = int(bg_quality) if bg_quality else None
    enable_aiwqs_bool = enable_aiwqs == "true" if enable_aiwqs else None
    enable_fat_tbp_bool = enable_fat_tbp == "true" if enable_fat_tbp else None
    skip_detection_bool = skip_detection == "true" if skip_detection else False
    output_fmt = output_format if output_format and output_format != "source" else None
    is_source_format = output_format == "source" or not output_format

    # Generate request_id if not provided
    if not request_id:
        request_id = str(uuid.uuid4())

    # Read file bytes upfront
    upload_bytes = await file.read()
    format_hint = file.filename.split(".")[-1].lower() if file.filename else "jpg"
    original_filename = file.filename or "image.jpg"

    # Register for abort signaling
    abort_event = register_request(request_id)

    async def event_stream():
        nonlocal output_fmt
        start_time = time.time()
        loop = asyncio.get_event_loop()

        def send_event(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        def check_abort():
            return abort_event.is_set()

        async def check_pause():
            """Wait if the request is currently paused."""
            with _pause_lock:
                event = _pause_registry.get(request_id)
            if event:
                if not event.is_set():
                    logger.info(f"Pipeline WAITING (Paused) for request_id: {request_id}")
                await event.wait()

        # Flags to guarantee cleanup in finally regardless of exit path
        _job_started = False
        _job_ended   = False

        try:
            # Acquire semaphore slot (wait if all slots busy)
            async with _semaphore:
                track_job_start(request_id, original_filename, "input")
                _job_started = True

                # ─── 1. INPUT (0–15%) ──────────────────────────────────
                yield send_event("progress", {"stage": "input", "percentage": 0, "status_text": "LOADING INPUT"})

                input_start = time.time()
                try:
                    standardized = await loop.run_in_executor(
                        _thread_pool,
                        lambda: input_module.process(upload_bytes, format_hint=format_hint)
                    )
                    input_time = (time.time() - input_start) * 1000
                    original_size = standardized.metadata.file_size_bytes
                    original_format = standardized.metadata.original_format
                except Exception as e:
                    yield send_event("error", {"detail": f"Input processing failed: {str(e)}"})
                    return

                await check_pause()
                if check_abort():
                    yield send_event("error", {"detail": "Processing aborted"})
                    return

                # Resolve "source" format to the actual original format
                if is_source_format and output_fmt is None:
                    fmt_map = {"jpeg": "jpeg", "jpg": "jpeg", "png": "png", "heic": "heic", "heif": "heic"}
                    output_fmt = fmt_map.get(original_format.lower(), "jpeg")

                # ─── 1.5. IMAGEMAGICK QUALITY ESTIMATION ──────────────
                track_job_stage(request_id, "quality_estimation")
                try:
                    estimated_quality = await loop.run_in_executor(
                        _thread_pool,
                        lambda: estimate_quality(upload_bytes, format_hint=format_hint)
                    )
                except Exception:
                    estimated_quality = 95
                logger.info(f"[{request_id[:8]}] Estimated quality: {estimated_quality}")

                yield send_event("progress", {"stage": "input", "percentage": 15, "status_text": "INPUT COMPLETE"})
                yield send_event("quality_estimated", {"estimated_quality": estimated_quality})
                await asyncio.sleep(0.05)

                await check_pause()
                if check_abort():
                    yield send_event("error", {"detail": "Processing aborted"})
                    return

                # ─── 2. DETECTION (15–50%) ─────────────────────────────
                yield send_event("progress", {"stage": "detection", "percentage": 20, "status_text": "DETECTING ROI"})
                track_job_stage(request_id, "detection")

                detect_start = time.time()
                if enable_aiwqs_bool is not None:
                    detection_module.config["enable_aiw_qs"] = enable_aiwqs_bool

                if skip_detection_bool and mask_base64:
                    # ── Mask bypass: decode user-painted mask, skip YOLO ──
                    import io as _io
                    from PIL import Image as _PILImage

                    mask_bytes = base64.b64decode(mask_base64)
                    mask_img = _PILImage.open(_io.BytesIO(mask_bytes)).convert("L")
                    h, w = standardized.image_array.shape[:2]
                    mask_img = mask_img.resize((w, h), _PILImage.NEAREST)
                    roi_mask = np.array(mask_img) > 127          # True = ROI (painted green)
                    bg_mask  = ~roi_mask                          # True = background

                    roi_pixels = int(roi_mask.sum())
                    bg_pixels  = int(bg_mask.sum())
                    total_px   = h * w

                    # Compute actual bounding box from the painted mask
                    mask_ys, mask_xs = np.where(roi_mask)
                    if len(mask_xs) > 0:
                        mask_bbox = {
                            'x_min': float(mask_xs.min()) / w,
                            'y_min': float(mask_ys.min()) / h,
                            'x_max': float(mask_xs.max()) / w,
                            'y_max': float(mask_ys.max()) / h,
                        }
                    else:
                        mask_bbox = {'x_min': 0.0, 'y_min': 0.0, 'x_max': 1.0, 'y_max': 1.0}

                    det_out_dict = {
                        'roi_regions': [{
                            'region_id': 0,
                            'region_type': 'foreground',
                            'bbox': mask_bbox,
                            'mask': roi_mask.tolist(),
                            'importance_score': 1.0,
                            'detected_objects': [{'class_id': 0,
                                                  'class_name': 'manual_roi',
                                                  'confidence': 1.0,
                                                  'bbox': mask_bbox,
                                                  'area_pixels': roi_pixels,
                                                  'area_percentage': roi_pixels / total_px,
                                                  'importance_score': 1.0}],
                            'area_pixels': roi_pixels,
                            'area_percentage': roi_pixels / total_px,
                            'edge_complexity': 0.0,
                            'color_variance': 0.0,
                            'metadata': {}
                        }],
                        'background_region': {
                            'region_id': 999,
                            'region_type': 'background',
                            'bbox': {'x_min': 0.0, 'y_min': 0.0, 'x_max': 1.0, 'y_max': 1.0},
                            'mask': bg_mask.tolist(),
                            'importance_score': 0.0,
                            'area_pixels': bg_pixels,
                            'area_percentage': bg_pixels / total_px,
                            'edge_complexity': 0.0,
                            'color_variance': 0.0,
                            'metadata': {}
                        },
                        'detection_metadata': {
                            'num_objects_detected': 1,
                            'model': 'manual_mask',
                            'confidence_threshold': 1.0,
                        },
                        'processing_time_ms': 0.0,
                        'model_used': 'manual_mask',
                        'enhancement_applied': False,
                        'timestamp': time.time(),
                    }
                    det_out_obj = None   # no YOLO object; _draw_detection_boxes handles None
                    detect_time = (time.time() - detect_start) * 1000
                    num_objects = 1
                else:
                    try:
                        det_out_obj = await loop.run_in_executor(
                            _thread_pool,
                            lambda: detection_module.detect(standardized.to_detection_input())
                        )
                        det_out_dict = detection_module.export_to_dict(det_out_obj)
                        detect_time = (time.time() - detect_start) * 1000
                        num_objects = det_out_dict['detection_metadata']['num_objects_detected']
                    except Exception as e:
                        yield send_event("error", {"detail": f"Detection failed: {str(e)}"})
                        return

                await check_pause()
                if check_abort():
                    yield send_event("error", {"detail": "Processing aborted"})
                    return

                yield send_event("detection_done", {"objects_detected": num_objects})
                yield send_event("progress", {"stage": "detection", "percentage": 50, "status_text": "DETECTION COMPLETE"})
                await asyncio.sleep(0.05)

                # ─── 3. DECISION (50–70%) ──────────────────────────────
                yield send_event("progress", {"stage": "decision", "percentage": 55, "status_text": "OPTIMIZING"})
                track_job_stage(request_id, "decision")

                decide_start = time.time()
                if manual_mode_bool and roi_quality_int is not None and bg_quality_int is not None:
                    # Slider values are percentages of the ImageMagick estimated quality
                    effective_roi = _compute_effective_quality(roi_quality_int, estimated_quality)
                    effective_bg = _compute_effective_quality(bg_quality_int, estimated_quality)
                    logger.info(
                        f"[{request_id[:8]}] Manual mode: slider ROI={roi_quality_int}%, BG={bg_quality_int}% "
                        f"of estimated {estimated_quality} → effective ROI={effective_roi}, BG={effective_bg}"
                    )
                    dec_out_dict = await loop.run_in_executor(
                        _thread_pool,
                        lambda: decision_module.create_manual_decision(
                            detection_output=det_out_dict,
                            roi_quality=effective_roi,
                            bg_quality=effective_bg,
                            original_file_size=original_size,
                        )
                    )
                    decide_time = (time.time() - decide_start) * 1000
                else:
                    try:
                        dec_out_obj = await loop.run_in_executor(
                            _thread_pool,
                            lambda: decision_module.decide(
                                detection_output=det_out_dict,
                                original_file_size=original_size,
                                original_format=original_format,
                                max_quality_cap=estimated_quality
                            )
                        )
                        dec_out_dict = decision_module.export_to_dict(dec_out_obj)
                        decide_time = (time.time() - decide_start) * 1000

                        # Log auto quality choices to terminal
                        for rp in dec_out_dict.get('region_parameters', []):
                            logger.info(
                                f"[{request_id[:8]}] Auto quality: "
                                f"region {rp['region_id']} → Q{rp['quality']}"
                            )
                    except Exception as e:
                        yield send_event("error", {"detail": f"Decision failed: {str(e)}"})
                        return

                await check_pause()
                if check_abort():
                    yield send_event("error", {"detail": "Processing aborted"})
                    return

                yield send_event("progress", {"stage": "decision", "percentage": 70, "status_text": "DECISION COMPLETE"})
                await asyncio.sleep(0.05)

                # ─── 4. COMPRESSION (70–100%) ──────────────────────────
                yield send_event("progress", {"stage": "compression", "percentage": 75, "status_text": "COMPRESSING"})
                track_job_stage(request_id, "compression")

                compress_start = time.time()
                original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)

                if enable_fat_tbp_bool is not None:
                    compression_module.enable_fat_tbp = enable_fat_tbp_bool

                # Determine actual output codec
                actual_output_format = output_fmt
                if actual_output_format:
                    fmt_map = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "heic": "heic"}
                    actual_output_format = fmt_map.get(actual_output_format.lower(), actual_output_format.lower())

                try:
                    comp_result = await loop.run_in_executor(
                        _thread_pool,
                        lambda: compression_module.compress(
                            original_bgr, dec_out_dict, det_out_dict,
                            output_format=actual_output_format
                        )
                    )
                    compress_time = (time.time() - compress_start) * 1000

                    if not comp_result.success:
                        yield send_event("error", {"detail": f"Compression failed: {comp_result.error_message}"})
                        return

                    compressed_size = comp_result.file_size_bytes
                except Exception as e:
                    yield send_event("error", {"detail": f"Compression failed: {str(e)}"})
                    return

                await check_pause()
                if check_abort():
                    yield send_event("error", {"detail": "Processing aborted"})
                    return

                yield send_event("progress", {"stage": "compression", "percentage": 95, "status_text": "FINALIZING"})
                await asyncio.sleep(0.05)

                # ─── 5. PREPARE RESPONSE ───────────────────────────────
                total_time_ms = (time.time() - start_time) * 1000.0

                # Prepare images
                if det_out_obj is not None:
                    original_with_boxes_bgr = _draw_detection_boxes(original_bgr, det_out_obj)
                else:
                    original_with_boxes_bgr = _draw_detection_boxes_from_dict(original_bgr, det_out_dict)

                size_reduction_percent = ((original_size - compressed_size) / original_size) * 100 if original_size > 0 else 0

                # Determine compressed format
                compressed_format = comp_result.codec_used
                if compressed_format == "jpeg":
                    compressed_format = "jpg"

                images = {
                    "original_base64": _bgr_to_jpeg_base64(original_bgr, quality=95),
                    "original_with_boxes_base64": _bgr_to_jpeg_base64(original_with_boxes_bgr, quality=95),
                    "compressed_base64": _bytes_to_base64(comp_result.compressed_data),
                    "compressed_format": compressed_format,
                    "original_format": original_format,
                }

                # If output is HEIC, add a JPG preview for browser compatibility
                is_heic_output = comp_result.codec_used in ("heic", "heif")
                if is_heic_output:
                    try:
                        from PIL import Image
                        import io
                        import pillow_heif
                        pillow_heif.register_heif_opener()
                        heic_img = Image.open(io.BytesIO(comp_result.compressed_data))
                        heic_rgb = np.array(heic_img)
                        heic_bgr = cv2.cvtColor(heic_rgb, cv2.COLOR_RGB2BGR)
                        images["compressed_preview_base64"] = _bgr_to_jpeg_base64(heic_bgr, quality=90)
                    except Exception:
                        images["compressed_preview_base64"] = _bgr_to_jpeg_base64(original_bgr, quality=60)

                # FAT-TBP tiers
                fat_tbp_data = None
                if enable_fat_tbp_bool and hasattr(compression_module, 'enable_fat_tbp') and compression_module.enable_fat_tbp:
                    try:
                        preview_data = compression_module.generate_preview(original_bgr, comp_result)
                        if preview_data.enhancement_data:
                            tier1 = preview_data.enhancement_data.get("tier1", {})
                            tier2 = preview_data.enhancement_data.get("tier2", {})
                            fat_tbp_data = {
                                "tier1_base64": _bytes_to_base64(tier1["data"]) if tier1.get("data") else "",
                                "tier2_base64": _bytes_to_base64(tier2["data"]) if tier2.get("data") else "",
                                "tier1_quality": tier1.get("quality", 20),
                                "tier2_quality": tier2.get("quality", 80),
                            }
                    except Exception:
                        pass

                # Compute compression ratio string
                if original_size > 0 and compressed_size > 0:
                    ratio = original_size / compressed_size
                    ratio_str = f"{ratio:.0f}:1"
                else:
                    ratio_str = "N/A"

                det_meta = det_out_dict.get("detection_metadata", {})

                result = {
                    "request_id": request_id,
                    "session_id": session_id or "",
                    "summary": {
                        "ssim_overall": comp_result.ssim_metrics.overall,
                        "compressed_size_bytes": compressed_size,
                        "original_size_bytes": original_size,
                        "size_reduction_percent": size_reduction_percent,
                        "original_resolution": {
                            "width": standardized.metadata.width,
                            "height": standardized.metadata.height,
                        },
                        "original_format": original_format,
                        "compressed_format": compressed_format,
                        "compression_ratio": ratio_str,
                        "num_objects_detected": det_meta.get("num_objects_detected", 0),
                        "total_time_ms": total_time_ms,
                        "time_input": input_time,
                        "time_detect": detect_time,
                        "time_decide": decide_time,
                        "time_compress": compress_time,
                        "original_filename": original_filename,
                        "estimated_quality": estimated_quality,
                    },
                    "detection_overview": {
                        "classes": det_meta.get("detection_classes", []),
                        "num_objects_detected": det_meta.get("num_objects_detected", 0),
                        "roi_regions": _regions_for_frontend(det_out_dict.get("roi_regions", [])),
                    },
                    "images": images,
                }

                if fat_tbp_data:
                    result["fat_tbp"] = fat_tbp_data

                # Track stats
                track_job_end(
                    request_id,
                    ssim=comp_result.ssim_metrics.overall,
                    reduction=size_reduction_percent,
                    time_ms=total_time_ms
                )
                _job_ended = True

                yield send_event("progress", {"stage": "complete", "percentage": 100, "status_text": "COMPLETE"})
                yield send_event("complete", result)

        finally:
            # Always remove job from active tracking — covers abort, OOM, or any
            # exception path that bypassed the happy-path track_job_end() call.
            if _job_started and not _job_ended:
                track_job_end(request_id, success=False)
            unregister_request(request_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


###############################################################################
# Lite Endpoint (kept for backward compatibility)
###############################################################################

@app.post("/api/v1/roi-compress-lite")
async def roi_compress_lite(
    file: UploadFile = File(...),
    manual_mode: Optional[bool] = None,
    roi_quality: Optional[int] = None,
    bg_quality: Optional[int] = None,
    enable_aiw_qs: Optional[bool] = None,
    enable_fat_tbp: Optional[bool] = None,
    _: None = Depends(rate_limiter),
) -> Dict[str, Any]:
    """Lightweight pipeline for PHP Frontend with manual mode support"""
    start_time = time.time()
    
    # 0. Validate
    if file.content_type not in {"image/jpeg", "image/png", "image/heic", "image/heif"}:
        raise HTTPException(status_code=400, detail="Unsupported image type")
    
    upload_bytes = await file.read()
    format_hint = file.filename.split(".")[-1].lower()
    
    # 1. INPUT
    input_start = time.time()
    try:
        standardized = input_module.process(upload_bytes, format_hint=format_hint)
        input_time = (time.time() - input_start) * 1000
        original_size = standardized.metadata.file_size_bytes
        logger.info(f"Processed image: {standardized.metadata.width}x{standardized.metadata.height}, "
                   f"format={standardized.metadata.original_format}, "
                   f"size={_format_bytes(original_size)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Input processing failed: {e}")

    # 1.5. Quality estimation
    try:
        estimated_quality = estimate_quality(upload_bytes, format_hint=format_hint)
    except Exception:
        estimated_quality = 95

    # 2. DETECTION
    detect_start = time.time()
    if enable_aiw_qs is not None:
        detection_module.config["enable_aiw_qs"] = enable_aiw_qs
    
    aiw_enabled = detection_module.config.get("enable_aiw_qs", False)
    
    try:
        det_out_obj = detection_module.detect(standardized.to_detection_input())
        det_out_dict = detection_module.export_to_dict(det_out_obj)
        detect_time = (time.time() - detect_start) * 1000
        
        logger.info(f"Detection complete: {det_out_dict['detection_metadata']['num_objects_detected']} objects detected "
                   f"(AIW-QS: {'enabled' if aiw_enabled else 'disabled'})")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    # 3. DECISION
    decide_start = time.time()
    
    if manual_mode and roi_quality is not None and bg_quality is not None:
        # Slider values are percentages of the ImageMagick estimated quality
        effective_roi = _compute_effective_quality(roi_quality, estimated_quality)
        effective_bg = _compute_effective_quality(bg_quality, estimated_quality)
        logger.info(
            f"Manual mode: slider ROI={roi_quality}%, BG={bg_quality}% "
            f"of estimated {estimated_quality} → effective ROI={effective_roi}, BG={effective_bg}"
        )
        
        if effective_roi == effective_bg:
            logger.info("Using uniform compression (equal quality)")
        
        dec_out_dict = decision_module.create_manual_decision(
            detection_output=det_out_dict,
            roi_quality=effective_roi,
            bg_quality=effective_bg,
            original_file_size=original_size,
        )
        decide_time = (time.time() - decide_start) * 1000
    else:
        try:
            dec_out_obj = decision_module.decide(
                detection_output=det_out_dict,
                original_file_size=original_size,
                original_format=standardized.metadata.original_format,
                max_quality_cap=estimated_quality
            )
            dec_out_dict = decision_module.export_to_dict(dec_out_obj)
            decide_time = (time.time() - decide_start) * 1000
            
            logger.info(f"Decision complete: codec={dec_out_dict['codec_selection']['codec']}, "
                       f"estimated size={_format_bytes(dec_out_dict['estimated_total_size_bytes'])}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Decision failed: {e}")

    # 4. COMPRESSION
    compress_start = time.time()
    original_bgr = cv2.cvtColor(standardized.image_array, cv2.COLOR_RGB2BGR)
    
    if enable_fat_tbp is not None:
        compression_module.enable_fat_tbp = enable_fat_tbp

    try:
        comp_result = compression_module.compress(original_bgr, dec_out_dict, det_out_dict)
        compress_time = (time.time() - compress_start) * 1000
        
        if not comp_result.success:
            raise HTTPException(status_code=500, detail=f"Compression failed: {comp_result.error_message}")
        
        comp_dict = compression_module.export_to_dict(comp_result)
        compressed_size = comp_result.file_size_bytes
        
        actual_reduction = ((original_size - compressed_size) / original_size) * 100 if original_size > 0 else 0
        
        logger.info(f"Compression complete: {_format_bytes(compressed_size)} "
                   f"({actual_reduction:.2f}% reduction), "
                   f"SSIM={comp_result.ssim_metrics.overall:.3f}")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compression failed: {e}")

    # 5. PREPARE LITE RESPONSE
    total_time_ms = (time.time() - start_time) * 1000.0
    det_meta = det_out_dict.get("detection_metadata", {})
    
    original_with_boxes_bgr = _draw_detection_boxes(original_bgr, det_out_obj)

    size_reduction_percent = ((original_size - compressed_size) / original_size) * 100 if original_size > 0 else 0

    response = {
        "summary": {
            "ssim_overall": comp_dict["ssim_metrics"]["overall"],
            "compressed_size_bytes": compressed_size,
            "original_size_bytes": original_size,
            "size_reduction_percent": size_reduction_percent,
            "original_resolution": {
                "width": standardized.metadata.width,
                "height": standardized.metadata.height,
            },
            "num_objects_detected": det_meta.get("num_objects_detected", 0),
            "total_time_ms": total_time_ms,
            "time_input": input_time,
            "time_detect": detect_time,
            "time_decide": decide_time,
            "time_compress": compress_time,
            "estimated_quality": estimated_quality,
        },
        "detection_overview": {
            "classes": det_meta.get("detection_classes", []),
            "num_objects_detected": det_meta.get("num_objects_detected", 0),
            "roi_regions": _regions_for_frontend(det_out_dict.get("roi_regions", [])),
        },
        "images": {
            "original_base64": _bgr_to_jpeg_base64(original_bgr, quality=95),
            "original_with_boxes_base64": _bgr_to_jpeg_base64(original_with_boxes_bgr, quality=90),
            "compressed_base64": _bytes_to_base64(comp_result.compressed_data),
        },
    }
    
    logger.info(f"Pipeline complete in {total_time_ms:.0f}ms: "
               f"{_format_bytes(original_size)} → {_format_bytes(compressed_size)} "
               f"({size_reduction_percent:.2f}% reduction)")

    return response


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
