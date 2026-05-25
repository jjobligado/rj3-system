"""
Time & Space Complexity Profiler for ROI-based Adaptive Image Compression System

Measures per-algorithm:
  - Peak CPU RAM (tracemalloc)
  - GPU VRAM (torch.cuda)
  - Execution time (time.perf_counter)

Compares algorithms HEAD-TO-HEAD within each module category:
  - Segmentation : YOLOv11n vs YOLOv8n
  - Decision     : MLP vs Random Forest
  - Quality Metric: SSIM vs MS-SSIM

IMPORTANT: A warmup pass is run before profiling to eliminate CUDA JIT
compilation, cuDNN autotuning, and PyTorch lazy-initialization overhead
that would otherwise inflate the first measurement.

Usage:
    python tests/test_space_complexity.py
    python tests/test_space_complexity.py --image path/to/img
"""

import sys
import os
import gc
import time
import json
import tracemalloc
import argparse
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass, field, asdict

import numpy as np
import cv2
from PIL import Image

# -- Ensure project root is on sys.path --------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# -- Optional torch / CUDA ---------------------------------------------------
try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False


# ======================================================================
# Data structures
# ======================================================================

@dataclass
class ModuleMetrics:
    """Metrics captured for a single algorithm run at one resolution."""
    algorithm: str
    module_category: str
    resolution_label: str
    width: int
    height: int
    pixels: int
    peak_ram_bytes: int = 0
    gpu_vram_bytes: int = 0
    time_ms: float = 0.0


# ======================================================================
# Resolution targets
# ======================================================================

RESOLUTIONS = [
    ("480p",  640,  480),
    ("720p",  1280, 720),
    ("1080p", 1920, 1080),
    ("2K",    2560, 1440),
    ("4K",    3840, 2160),
]

# Algorithm definitions
SEGMENTATION_ALGOS = [
    ("yolov11n", "models/yolov11n-seg.pt", "YOLOv11n"),
    ("yolov8n",  "models/yolov8n-seg.pt",  "YOLOv8n"),
]

DECISION_ALGOS = [
    ("mlp",           "MLP"),
    ("random_forest", "Random Forest"),
]

SSIM_ALGOS = [
    ("ssim",    "SSIM"),
    ("ms_ssim", "MS-SSIM"),
]


# ======================================================================
# Memory & timing helpers
# ======================================================================

def _reset_tracemalloc():
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()


def _peak_tracemalloc() -> int:
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def _gpu_mem_before() -> int:
    if CUDA_AVAILABLE:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated()
    return 0


def _gpu_mem_peak_delta(before: int) -> int:
    if CUDA_AVAILABLE:
        torch.cuda.synchronize()
        return max(0, torch.cuda.max_memory_allocated() - before)
    return 0


def load_and_resize(image_path: str, w: int, h: int) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize((w, h), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


# ======================================================================
# Warmup: run every algorithm once on a small image to trigger
# CUDA JIT, cuDNN autotuning, and PyTorch lazy init.
# ======================================================================

def warmup_all(image_path: str):
    """Run all algorithms once on a small 320x240 image to eliminate
    first-run initialization overhead from actual measurements."""
    import io as _io
    from backend.modules.input_module import InputModule, ProcessingMode
    from backend.modules.detection_module import DetectionModule
    from backend.modules.decision_module import DecisionModule
    from backend.modules.compression_module import CompressionModule

    print("\n  Warmup phase (eliminating CUDA JIT / cuDNN autotuning overhead)...")

    # Small warmup image
    warmup_rgb = load_and_resize(image_path, 320, 240)
    warmup_h, warmup_w = 240, 320

    # 1) Input Module warmup
    print("    Input Module ...", end=" ", flush=True)
    pil_img = Image.fromarray(warmup_rgb)
    buf = _io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    jpeg_bytes = buf.getvalue()
    inp_module = InputModule(mode=ProcessingMode.SERVER)
    input_result = inp_module.process(jpeg_bytes, format_hint="jpg")
    print("done")

    # 2) Segmentation warmup (both models)
    input_dict = input_result.to_detection_input()
    det_dicts = {}
    for algo_key, model_path, algo_label in SEGMENTATION_ALGOS:
        print(f"    Segmentation [{algo_label}] ...", end=" ", flush=True)
        config_path = PROJECT_ROOT / "backend" / "config" / "detection_config.yaml"
        config_path_str = str(config_path) if config_path.exists() else None

        det_module = DetectionModule.__new__(DetectionModule)
        det_module.config = det_module._load_config(config_path_str)
        det_module.config["segmentation_algorithm"] = algo_key
        det_module.config["model_path"] = model_path
        det_module.config["enable_aiw_qs"] = False
        det_module.quadtree = None
        det_module._init_algorithm()
        det_output = det_module.detect(input_dict)
        det_dicts[algo_key] = det_module.export_to_dict(det_output)
        print("done")

    shared_det_dict = det_dicts[SEGMENTATION_ALGOS[0][0]]

    # 3) Decision warmup (both algorithms)
    dec_dicts = {}
    for algo_key, algo_label in DECISION_ALGOS:
        print(f"    Decision [{algo_label}] ...", end=" ", flush=True)
        dec_module = DecisionModule.__new__(DecisionModule)
        dec_module.config = dec_module._load_config(None)
        dec_module.config["decision_algorithm"] = algo_key
        dec_module._init_algorithm()
        dec_output = dec_module.decide(shared_det_dict, original_file_size=100000, original_format="jpeg")
        dec_dicts[algo_key] = dec_module.export_to_dict(dec_output)
        print("done")

    shared_dec_dict = dec_dicts[DECISION_ALGOS[0][0]]

    # 4) Compression + SSIM warmup (both algorithms)
    warmup_bgr = cv2.cvtColor(warmup_rgb, cv2.COLOR_RGB2BGR)
    for algo_key, algo_label in SSIM_ALGOS:
        print(f"    Compression+SSIM [{algo_label}] ...", end=" ", flush=True)
        config_path = str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml")
        comp = CompressionModule.__new__(CompressionModule)
        comp.config = comp._load_config(config_path)
        comp.config["ssim_algorithm"] = algo_key
        comp.logger = comp._setup_logger()
        comp.temp_dir = Path(comp.config.get("temp_dir", "temp/compressed"))
        comp.temp_dir.mkdir(parents=True, exist_ok=True)
        comp.enable_fat_tbp = False
        comp.enable_preview = False
        comp.ssim_device = comp.config.get("ssim_device", "cpu")
        comp.available_codecs = comp._check_codec_support()
        comp._ssim_algorithm = None
        comp._init_ssim_algorithm()
        comp.compress(warmup_bgr, shared_dec_dict, shared_det_dict)
        print("done")

    # Flush all CUDA caches after warmup
    gc.collect()
    if CUDA_AVAILABLE:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print("  Warmup complete. All CUDA kernels compiled and cached.\n")


# ======================================================================
# Module profilers
# ======================================================================

def profile_input_module(image_rgb, res_label, w, h):
    import io as _io
    from backend.modules.input_module import InputModule, ProcessingMode

    pil_img = Image.fromarray(image_rgb)
    buf = _io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    jpeg_bytes = buf.getvalue()

    module = InputModule(mode=ProcessingMode.SERVER)

    gc.collect()
    gpu_before = _gpu_mem_before()
    _reset_tracemalloc()
    t0 = time.perf_counter()

    result = module.process(jpeg_bytes, format_hint="jpg")

    elapsed = (time.perf_counter() - t0) * 1000
    peak_ram = _peak_tracemalloc()
    gpu_delta = _gpu_mem_peak_delta(gpu_before)

    return ModuleMetrics(
        algorithm="InputModule", module_category="input",
        resolution_label=res_label, width=w, height=h, pixels=w * h,
        peak_ram_bytes=peak_ram, gpu_vram_bytes=gpu_delta, time_ms=elapsed,
    ), result


def profile_segmentation(image_rgb, input_result, algo_name, model_path, res_label, w, h):
    from backend.modules.detection_module import DetectionModule

    input_dict = input_result.to_detection_input()
    config_path = PROJECT_ROOT / "backend" / "config" / "detection_config.yaml"
    config_path_str = str(config_path) if config_path.exists() else None

    det_module = DetectionModule.__new__(DetectionModule)
    det_module.config = det_module._load_config(config_path_str)
    det_module.config["segmentation_algorithm"] = algo_name
    det_module.config["model_path"] = model_path
    det_module.config["enable_aiw_qs"] = False
    det_module.quadtree = None
    det_module._init_algorithm()

    gc.collect()
    gpu_before = _gpu_mem_before()
    _reset_tracemalloc()
    t0 = time.perf_counter()

    det_output = det_module.detect(input_dict)

    elapsed = (time.perf_counter() - t0) * 1000
    peak_ram = _peak_tracemalloc()
    gpu_delta = _gpu_mem_peak_delta(gpu_before)

    det_dict = det_module.export_to_dict(det_output)

    return ModuleMetrics(
        algorithm=algo_name, module_category="segmentation",
        resolution_label=res_label, width=w, height=h, pixels=w * h,
        peak_ram_bytes=peak_ram, gpu_vram_bytes=gpu_delta, time_ms=elapsed,
    ), det_dict


def profile_decision(det_dict, algo_name, file_size, res_label, w, h):
    from backend.modules.decision_module import DecisionModule

    dec_module = DecisionModule.__new__(DecisionModule)
    dec_module.config = dec_module._load_config(None)
    dec_module.config["decision_algorithm"] = algo_name
    dec_module._init_algorithm()

    gc.collect()
    gpu_before = _gpu_mem_before()
    _reset_tracemalloc()
    t0 = time.perf_counter()

    dec_output = dec_module.decide(det_dict, original_file_size=file_size, original_format="jpeg")

    elapsed = (time.perf_counter() - t0) * 1000
    peak_ram = _peak_tracemalloc()
    gpu_delta = _gpu_mem_peak_delta(gpu_before)

    dec_dict = dec_module.export_to_dict(dec_output)

    return ModuleMetrics(
        algorithm=algo_name, module_category="decision",
        resolution_label=res_label, width=w, height=h, pixels=w * h,
        peak_ram_bytes=peak_ram, gpu_vram_bytes=gpu_delta, time_ms=elapsed,
    ), dec_dict


def profile_ssim(image_rgb, det_dict, dec_dict, ssim_algo_name, res_label, w, h):
    from backend.modules.compression_module import CompressionModule

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    config_path = str(PROJECT_ROOT / "backend" / "config" / "compression_config.yaml")
    comp = CompressionModule.__new__(CompressionModule)
    comp.config = comp._load_config(config_path)
    comp.config["ssim_algorithm"] = ssim_algo_name
    comp.logger = comp._setup_logger()
    comp.temp_dir = Path(comp.config.get("temp_dir", "temp/compressed"))
    comp.temp_dir.mkdir(parents=True, exist_ok=True)
    comp.enable_fat_tbp = False
    comp.enable_preview = False
    comp.ssim_device = comp.config.get("ssim_device", "cpu")
    comp.available_codecs = comp._check_codec_support()
    comp._ssim_algorithm = None
    comp._init_ssim_algorithm()

    gc.collect()
    gpu_before = _gpu_mem_before()
    _reset_tracemalloc()
    t0 = time.perf_counter()

    result = comp.compress(image_bgr, dec_dict, det_dict)

    elapsed = (time.perf_counter() - t0) * 1000
    peak_ram = _peak_tracemalloc()
    gpu_delta = _gpu_mem_peak_delta(gpu_before)

    return ModuleMetrics(
        algorithm=ssim_algo_name, module_category="ssim",
        resolution_label=res_label, width=w, height=h, pixels=w * h,
        peak_ram_bytes=peak_ram, gpu_vram_bytes=gpu_delta, time_ms=elapsed,
    )


# ======================================================================
# Formatting helpers
# ======================================================================

def _mb(b): return f"{b / 1024 / 1024:.2f}"
def _ms(t): return f"{t:.2f}"


def print_comparison_table(title, algo_a_label, algo_b_label, metrics_a, metrics_b):
    sep = "+" + "-"*12 + "+" + "-"*12 + ("+" + "-"*14) * 3 + ("+" + "-"*14) * 3 + "+"

    print(f"\n  {title}")
    print(f"  {'=' * len(title)}\n")
    print(sep)

    print(f"| {'':^10} | {'':^10} "
          f"| {algo_a_label:^44} "
          f"| {algo_b_label:^44} |")

    sub = "| {:^10} | {:^10} | {:^12} | {:^12} | {:^12} | {:^12} | {:^12} | {:^12} |"
    print(sep)
    print(sub.format("Res", "Pixels", "RAM (MB)", "VRAM (MB)", "Time (ms)",
                     "RAM (MB)", "VRAM (MB)", "Time (ms)"))
    print(sep)

    for ma, mb in zip(metrics_a, metrics_b):
        print(f"| {ma.resolution_label:^10} | {ma.pixels:>10,} "
              f"| {_mb(ma.peak_ram_bytes):>12} | {_mb(ma.gpu_vram_bytes):>12} | {_ms(ma.time_ms):>12} "
              f"| {_mb(mb.peak_ram_bytes):>12} | {_mb(mb.gpu_vram_bytes):>12} | {_ms(mb.time_ms):>12} |")

    print(sep)


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Time & Space Complexity Profiler")
    parser.add_argument("--image", default=str(PROJECT_ROOT.parent / "Sample.jpg"))
    args = parser.parse_args()

    image_path = args.image
    if not Path(image_path).exists():
        print(f"ERROR: Image not found: {image_path}")
        sys.exit(1)

    print()
    print("=" * 80)
    print("  TIME & SPACE COMPLEXITY PROFILER")
    print("  ROI-based Adaptive Image Compression System")
    print("=" * 80)
    print(f"  Image : {image_path}")
    print(f"  CUDA  : {'Available (' + torch.cuda.get_device_name(0) + ')' if CUDA_AVAILABLE else 'Not available'}")
    print(f"  Resolutions: {', '.join(r[0] for r in RESOLUTIONS)}")
    print("=" * 80)

    # ================================================================
    # WARMUP PHASE - eliminate CUDA JIT / cuDNN autotuning overhead
    # ================================================================
    warmup_all(image_path)

    # ================================================================
    # PROFILING PHASE - actual measurements (post-warmup)
    # ================================================================
    all_metrics: Dict[str, Dict[str, List[ModuleMetrics]]] = {
        "input": {"InputModule": []},
        "segmentation": {a[0]: [] for a in SEGMENTATION_ALGOS},
        "decision": {a[0]: [] for a in DECISION_ALGOS},
        "ssim": {a[0]: [] for a in SSIM_ALGOS},
    }

    for res_label, w, h in RESOLUTIONS:
        pixels = w * h
        print(f"--- {res_label} ({w}x{h}, {pixels:,} px) ---")

        image_rgb = load_and_resize(image_path, w, h)
        file_size = pixels * 3

        # 1) Input Module
        print(f"  Input Module ...", end=" ", flush=True)
        input_metric, input_result = profile_input_module(image_rgb, res_label, w, h)
        all_metrics["input"]["InputModule"].append(input_metric)
        print(f"done ({_ms(input_metric.time_ms)} ms, {_mb(input_metric.peak_ram_bytes)} MB)")
        gc.collect()

        # 2) Segmentation
        det_dicts = {}
        for algo_key, model_path, algo_label in SEGMENTATION_ALGOS:
            print(f"  Segmentation [{algo_label}] ...", end=" ", flush=True)
            metric, det_dict = profile_segmentation(
                image_rgb, input_result, algo_key, model_path, res_label, w, h
            )
            all_metrics["segmentation"][algo_key].append(metric)
            det_dicts[algo_key] = det_dict
            print(f"done ({_ms(metric.time_ms)} ms, {_mb(metric.peak_ram_bytes)} MB)")
            gc.collect()
            if CUDA_AVAILABLE:
                torch.cuda.empty_cache()

        shared_det_dict = det_dicts[SEGMENTATION_ALGOS[0][0]]

        # 3) Decision
        dec_dicts = {}
        for algo_key, algo_label in DECISION_ALGOS:
            print(f"  Decision [{algo_label}] ...", end=" ", flush=True)
            metric, dec_dict = profile_decision(
                shared_det_dict, algo_key, file_size, res_label, w, h
            )
            all_metrics["decision"][algo_key].append(metric)
            dec_dicts[algo_key] = dec_dict
            print(f"done ({_ms(metric.time_ms)} ms, {_mb(metric.peak_ram_bytes)} MB)")
            gc.collect()

        shared_dec_dict = dec_dicts[DECISION_ALGOS[0][0]]

        # 4) SSIM / Quality Metrics
        for algo_key, algo_label in SSIM_ALGOS:
            print(f"  Compression+SSIM [{algo_label}] ...", end=" ", flush=True)
            metric = profile_ssim(
                image_rgb, shared_det_dict, shared_dec_dict, algo_key, res_label, w, h
            )
            all_metrics["ssim"][algo_key].append(metric)
            print(f"done ({_ms(metric.time_ms)} ms, {_mb(metric.peak_ram_bytes)} MB)")
            gc.collect()
            if CUDA_AVAILABLE:
                torch.cuda.empty_cache()

        print()

    # ================================================================
    # Print results
    # ================================================================
    print("=" * 80)
    print("  RESULTS")
    print("=" * 80)

    # Input Module table
    print(f"\n  Input Module (standalone)")
    print(f"  {'=' * 25}\n")
    sep = "+" + "-"*12 + "+" + "-"*12 + "+" + "-"*14 + "+" + "-"*14 + "+" + "-"*14 + "+"
    print(sep)
    print(f"| {'Res':^10} | {'Pixels':^10} | {'RAM (MB)':^12} | {'VRAM (MB)':^12} | {'Time (ms)':^12} |")
    print(sep)
    for m in all_metrics["input"]["InputModule"]:
        print(f"| {m.resolution_label:^10} | {m.pixels:>10,} "
              f"| {_mb(m.peak_ram_bytes):>12} | {_mb(m.gpu_vram_bytes):>12} | {_ms(m.time_ms):>12} |")
    print(sep)

    # Segmentation comparison
    sa, sb = SEGMENTATION_ALGOS
    print_comparison_table(
        f"Segmentation: {sa[2]} vs {sb[2]}",
        sa[2], sb[2],
        all_metrics["segmentation"][sa[0]],
        all_metrics["segmentation"][sb[0]],
    )

    # Decision comparison
    da, db = DECISION_ALGOS
    print_comparison_table(
        f"Decision: {da[1]} vs {db[1]}",
        da[1], db[1],
        all_metrics["decision"][da[0]],
        all_metrics["decision"][db[0]],
    )

    # SSIM comparison
    qa, qb = SSIM_ALGOS
    print_comparison_table(
        f"Quality Metrics (Compression): {qa[1]} vs {qb[1]}",
        qa[1], qb[1],
        all_metrics["ssim"][qa[0]],
        all_metrics["ssim"][qb[0]],
    )

    # ================================================================
    # Recommendations
    # ================================================================
    print("\n" + "=" * 80)
    print("  RECOMMENDATIONS")
    print("=" * 80)

    ref = "1080p"

    categories = [
        ("Segmentation", "segmentation",
         [(sa[0], sa[2]), (sb[0], sb[2])]),
        ("Decision", "decision",
         [(da[0], da[1]), (db[0], db[1])]),
        ("Quality Metrics", "ssim",
         [(qa[0], qa[1]), (qb[0], qb[1])]),
    ]

    best_combo = {}
    for cat_name, cat_key, algos in categories:
        print(f"\n  {cat_name}:")
        ref_metrics = {}
        for algo_key, algo_label in algos:
            m = next(x for x in all_metrics[cat_key][algo_key] if x.resolution_label == ref)
            ref_metrics[algo_key] = m
            print(f"    {algo_label:20s} | RAM: {_mb(m.peak_ram_bytes):>8s} MB | "
                  f"VRAM: {_mb(m.gpu_vram_bytes):>8s} MB | Time: {_ms(m.time_ms):>8s} ms")

        best_ram = min(ref_metrics, key=lambda k: ref_metrics[k].peak_ram_bytes)
        best_ram_label = next(l for k, l in algos if k == best_ram)
        best_time = min(ref_metrics, key=lambda k: ref_metrics[k].time_ms)
        best_time_label = next(l for k, l in algos if k == best_time)

        print(f"    >> Best RAM:  {best_ram_label}")
        print(f"    >> Best Time: {best_time_label}")
        best_combo[cat_key] = (best_ram, best_ram_label, best_time, best_time_label)

    print(f"\n  Recommended combination (lowest RAM at {ref}):")
    print(f"    Segmentation  : {best_combo['segmentation'][1]}")
    print(f"    Decision      : {best_combo['decision'][1]}")
    print(f"    Quality Metric: {best_combo['ssim'][1]}")

    print(f"\n  Recommended combination (fastest at {ref}):")
    print(f"    Segmentation  : {best_combo['segmentation'][3]}")
    print(f"    Decision      : {best_combo['decision'][3]}")
    print(f"    Quality Metric: {best_combo['ssim'][3]}")

    # ================================================================
    # Save raw data as JSON for DOCX generator
    # ================================================================
    output_json = PROJECT_ROOT / "tests" / "complexity_results.json"
    serializable = {}
    for cat, algos_dict in all_metrics.items():
        serializable[cat] = {}
        for algo, metrics_list in algos_dict.items():
            serializable[cat][algo] = [asdict(m) for m in metrics_list]

    serializable["_best_combo"] = {}
    for cat_key, (br, brl, bt, btl) in best_combo.items():
        serializable["_best_combo"][cat_key] = {
            "best_ram_key": br, "best_ram_label": brl,
            "best_time_key": bt, "best_time_label": btl,
        }

    with open(output_json, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Raw data saved to: {output_json}")

    print("\n  Done.")
    print()


if __name__ == "__main__":
    main()
