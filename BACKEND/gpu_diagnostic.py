"""
GPU / Performance Diagnostic Script
====================================
Tests whether SSIM/Encoding/Region-compression are truly using GPU,
and profiles where the 40+ seconds are actually spent.

Usage:  python gpu_diagnostic.py
"""

import os
import sys
import time
import io

# Make sure we can import the backend modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from PIL import Image

# ───────────────────────────────────────────────────────────────
# 1. TORCH / CUDA AVAILABILITY
# ───────────────────────────────────────────────────────────────
print("=" * 70)
print("  GPU / PERFORMANCE DIAGNOSTIC")
print("=" * 70)

try:
    import torch
    print(f"\n[✓] PyTorch version : {torch.__version__}")
    print(f"[✓] CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"    CUDA device     : {torch.cuda.get_device_name(0)}")
        print(f"    CUDA version    : {torch.version.cuda}")
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"    GPU memory      : {mem:.1f} GB")
    else:
        print("    ⚠ CUDA is NOT available — everything runs on CPU!")
        print("    This likely explains the 40+ second compression times.")
except ImportError:
    print("\n[✗] PyTorch is NOT installed — SSIM falls back to scikit-image (CPU only)")

# ───────────────────────────────────────────────────────────────
# 2. LOAD THE TEST IMAGE
# ───────────────────────────────────────────────────────────────
IMAGE_PATH = os.path.join(os.path.dirname(__file__), "SAMPLES", "Two Persons.png")
# Adjust path: the SAMPLES folder is one level up
if not os.path.exists(IMAGE_PATH):
    IMAGE_PATH = os.path.join(os.path.dirname(__file__), "..", "SAMPLES", "Two Persons.png")
if not os.path.exists(IMAGE_PATH):
    # Try the user's known path
    IMAGE_PATH = r"d:\COLLEGE FOLDER\3RD YEAR\2ND TERM\Thesis 2\System\SAMPLES\Two Persons.png"

print(f"\n[Image] Loading: {IMAGE_PATH}")
if not os.path.exists(IMAGE_PATH):
    print("[✗] Image not found! Exiting.")
    sys.exit(1)

img_bgr = cv2.imread(IMAGE_PATH)
if img_bgr is None:
    print("[✗] cv2.imread returned None! Exiting.")
    sys.exit(1)

h, w = img_bgr.shape[:2]
file_size_kb = os.path.getsize(IMAGE_PATH) / 1024
print(f"[Image] Dimensions : {w} × {h} (pixels)")
print(f"[Image] File size  : {file_size_kb:.0f} KB")
print(f"[Image] Array size : {img_bgr.nbytes / (1024*1024):.1f} MB (in-memory)")

# ───────────────────────────────────────────────────────────────
# 3. PROFILE: SSIM COMPUTATION (the part that *should* be on GPU)
# ───────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("  PROFILING: SSIM COMPUTATION")
print("─" * 70)

# Create a slightly degraded version for SSIM comparison
pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
buf = io.BytesIO()
pil_img.save(buf, format='JPEG', quality=50)
buf.seek(0)
degraded = cv2.cvtColor(np.array(Image.open(buf)), cv2.COLOR_RGB2BGR)

# Grayscale conversion
gray_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
gray_deg = cv2.cvtColor(degraded, cv2.COLOR_BGR2GRAY)

# 3a. PyTorch SSIM on GPU (if available)
try:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[SSIM] PyTorch device: {device}")

    # Warm-up run (first CUDA call has overhead)
    t = torch.from_numpy(gray_orig.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    _ = t * 2
    if device.type == "cuda":
        torch.cuda.synchronize()
    del t

    # Timed run
    t0 = time.perf_counter()

    img1 = torch.from_numpy(gray_orig.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    img2 = torch.from_numpy(gray_deg.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

    window_size = 11
    sigma = 1.5
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g.unsqueeze(1) * g.unsqueeze(0)
    window = window.unsqueeze(0).unsqueeze(0)

    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad)
    mu2 = F.conv2d(img2, window, padding=pad)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 ** 2, window, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(img2 ** 2, window, padding=pad) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad) - mu1_mu2
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / denominator

    if device.type == "cuda":
        torch.cuda.synchronize()

    ssim_val = float(ssim_map.mean().cpu().item())
    t1 = time.perf_counter()
    print(f"[SSIM] PyTorch ({device}) : SSIM = {ssim_val:.6f}  |  Time = {(t1-t0)*1000:.1f} ms")

    # Also time it on CPU specifically for comparison
    if device.type == "cuda":
        t0_cpu = time.perf_counter()
        cpu_dev = torch.device("cpu")
        img1c = torch.from_numpy(gray_orig.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(cpu_dev)
        img2c = torch.from_numpy(gray_deg.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(cpu_dev)
        coordsc = torch.arange(window_size, dtype=torch.float32, device=cpu_dev) - window_size // 2
        gc = torch.exp(-(coordsc ** 2) / (2 * sigma ** 2))
        gc = gc / gc.sum()
        windowc = gc.unsqueeze(1) * gc.unsqueeze(0)
        windowc = windowc.unsqueeze(0).unsqueeze(0)
        mu1c = F.conv2d(img1c, windowc, padding=pad)
        mu2c = F.conv2d(img2c, windowc, padding=pad)
        ssim_cpu = float(((2*mu1c*mu2c+C1) * (2*(F.conv2d(img1c*img2c, windowc, padding=pad) - mu1c*mu2c)+C2) / ((mu1c**2 + mu2c**2 + C1) * (F.conv2d(img1c**2, windowc, padding=pad) - mu1c**2 + F.conv2d(img2c**2, windowc, padding=pad) - mu2c**2 + C2))).mean().item())
        t1_cpu = time.perf_counter()
        print(f"[SSIM] PyTorch (CPU)  : SSIM = {ssim_cpu:.6f}  |  Time = {(t1_cpu-t0_cpu)*1000:.1f} ms")

except ImportError:
    print("[SSIM] PyTorch not available — skipping")

# 3b. scikit-image SSIM fallback
try:
    from skimage.metrics import structural_similarity as skimage_ssim
    t0 = time.perf_counter()
    ssim_sk = skimage_ssim(gray_orig, gray_deg, data_range=255)
    t1 = time.perf_counter()
    print(f"[SSIM] scikit-image   : SSIM = {ssim_sk:.6f}  |  Time = {(t1-t0)*1000:.1f} ms")
except ImportError:
    print("[SSIM] scikit-image not available — skipping")

# ───────────────────────────────────────────────────────────────
# 4. PROFILE: REGION-BASED COMPRESSION (the REAL bottleneck?)
# ───────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("  PROFILING: REGION-BASED COMPRESSION (PIL JPEG encode/decode loop)")
print("─" * 70)
print("  This loop in _apply_quality_based_compression() encodes the ENTIRE")
print("  image as JPEG per unique quality level — this is 100% CPU-bound")
print("  and is likely the real 40-second bottleneck.")
print()

# Simulate the region-compression loop with a few quality levels
quality_levels = [30, 50, 70, 90]
total_region_time = 0

for qval in quality_levels:
    t0 = time.perf_counter()
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=qval)
    buf.seek(0)
    degraded = cv2.cvtColor(np.array(Image.open(buf)), cv2.COLOR_RGB2BGR)
    t1 = time.perf_counter()
    elapsed = (t1 - t0) * 1000
    total_region_time += elapsed
    print(f"  Quality {qval:3d}: encode+decode = {elapsed:.1f} ms  ({buf.tell()/1024:.0f} KB)")

print(f"\n  TOTAL for {len(quality_levels)} quality levels: {total_region_time:.1f} ms")
print(f"  (Each iteration processes the FULL {w}×{h} image)")

# ───────────────────────────────────────────────────────────────
# 5. PROFILE: FINAL ENCODING
# ───────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("  PROFILING: FINAL IMAGE ENCODING (single encode)")
print("─" * 70)

for codec, fmt, kw in [
    ("JPEG", "JPEG", {"quality": 75, "optimize": True, "progressive": True}),
    ("PNG", "PNG", {"compress_level": 6, "optimize": True}),
]:
    t0 = time.perf_counter()
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt, **kw)
    t1 = time.perf_counter()
    print(f"  {codec:6s}: {(t1-t0)*1000:.1f} ms  ({buf.tell()/1024:.0f} KB)")

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    t0 = time.perf_counter()
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    heif_file = pillow_heif.from_pillow(pil_img)
    heif_file.save(buf, quality=85)
    t1 = time.perf_counter()
    print(f"  HEIC  : {(t1-t0)*1000:.1f} ms  ({buf.tell()/1024:.0f} KB)")
except Exception as e:
    print(f"  HEIC  : not available ({e})")


# ───────────────────────────────────────────────────────────────
# 6. FULL PIPELINE SIMULATION
# ───────────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("  FULL COMPRESSION PIPELINE SIMULATION")
print("─" * 70)

t_total_start = time.perf_counter()

# Step A: Region compression (simulating 2 quality levels: ROI=75, BG=30)
t_region_start = time.perf_counter()
result = img_bgr.copy()

# Simulate: full-image JPEG at quality 30 (background)
pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
buf = io.BytesIO()
pil_img.save(buf, format='JPEG', quality=30)
buf.seek(0)
bg_degraded = cv2.cvtColor(np.array(Image.open(buf)), cv2.COLOR_RGB2BGR)

# Simulate: full-image JPEG at quality 75 (ROI)
buf2 = io.BytesIO()
pil_img.save(buf2, format='JPEG', quality=75)
buf2.seek(0)
roi_degraded = cv2.cvtColor(np.array(Image.open(buf2)), cv2.COLOR_RGB2BGR)

# Apply masks (simulate 30% ROI, 70% background)
roi_mask = np.zeros((h, w), dtype=bool)
roi_mask[h//4:3*h//4, w//4:3*w//4] = True
result[~roi_mask] = bg_degraded[~roi_mask]
result[roi_mask] = roi_degraded[roi_mask]

t_region = (time.perf_counter() - t_region_start) * 1000

# Step B: Final encoding
t_encode_start = time.perf_counter()
pil_result = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
buf_final = io.BytesIO()
pil_result.save(buf_final, format='JPEG', quality=75, optimize=True, progressive=True)
compressed_data = buf_final.getvalue()
t_encode = (time.perf_counter() - t_encode_start) * 1000

# Step C: SSIM
t_ssim_start = time.perf_counter()
try:
    import torch
    import torch.nn.functional as F
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_o = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g_c = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    i1 = torch.from_numpy(g_o.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    i2 = torch.from_numpy(g_c.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    ws = 11; sig = 1.5; c1 = (0.01*255)**2; c2 = (0.03*255)**2
    co = torch.arange(ws, dtype=torch.float32, device=device) - ws//2
    gg = torch.exp(-(co**2)/(2*sig**2)); gg = gg/gg.sum()
    win = gg.unsqueeze(1) * gg.unsqueeze(0); win = win.unsqueeze(0).unsqueeze(0)
    p = ws//2
    m1 = F.conv2d(i1,win,padding=p); m2 = F.conv2d(i2,win,padding=p)
    s1s = F.conv2d(i1**2,win,padding=p)-m1**2
    s2s = F.conv2d(i2**2,win,padding=p)-m2**2
    s12 = F.conv2d(i1*i2,win,padding=p)-m1*m2
    ssim_v = float(((2*m1*m2+c1)*(2*s12+c2)/((m1**2+m2**2+c1)*(s1s+s2s+c2))).mean().cpu().item())
    if device.type == "cuda":
        torch.cuda.synchronize()
except Exception:
    pass
t_ssim = (time.perf_counter() - t_ssim_start) * 1000

t_total = (time.perf_counter() - t_total_start) * 1000

print(f"\n  Region Compression : {t_region:8.1f} ms")
print(f"  Final Encoding     : {t_encode:8.1f} ms")
print(f"  SSIM Computation   : {t_ssim:8.1f} ms")
print(f"  ─────────────────────────────────")
print(f"  TOTAL              : {t_total:8.1f} ms")

print("\n" + "=" * 70)
print("  DIAGNOSIS")
print("=" * 70)

try:
    import torch
    if torch.cuda.is_available():
        print("""
  ✓ CUDA IS available. The SSIM computation runs on GPU.
  
  However, the SSIM part is typically only ~50-200ms of the total time.
  The REAL bottleneck is likely:
  
  1. _apply_quality_based_compression() — This encodes the FULL image
     as JPEG for EACH unique quality level using PIL (CPU-only).
     For a large image with multiple quality levels, this alone can
     take 5-20+ seconds.
     
  2. _encode_image() — Final PIL-based encoding is also CPU-only.
  
  3. HEIC encoding (if used) — pillow-heif is extremely CPU-heavy
     and can take 10-30+ seconds for large images.
  
  The config says ssim_device=gpu, but the GPU is only used for
  SSIM math — all image encoding is inherently CPU-bound via PIL.
""")
    else:
        print("""
  ⚠ CUDA is NOT available! PyTorch SSIM runs on CPU.
  
  Even with ssim_device=gpu in your config, torch.cuda.is_available()
  returns False, so the code falls back to CPU automatically.
  
  The bottleneck is a combination of:
  1. CPU-based SSIM (no GPU acceleration)
  2. CPU-based region compression (PIL JPEG loop)
  3. CPU-based final encoding
  
  To enable GPU SSIM, install PyTorch with CUDA:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
""")
except ImportError:
    print("""
  ✗ PyTorch is NOT installed. SSIM uses scikit-image (CPU only).
  All processing is CPU-bound.
""")

print("=" * 70)
