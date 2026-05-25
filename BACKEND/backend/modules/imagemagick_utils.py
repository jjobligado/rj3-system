"""
ImageMagick Utility Module for ROI-based Image Compression System

Provides:
- Quality estimation via ImageMagick `identify -verbose` (DCT-based)
- SSIM calculation via ImageMagick `compare -metric SSIM`

All images are converted to JPEG before quality estimation since
the system uses DCT technique and quality estimation is only
meaningful for JPEG-compressed data.
"""

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("backend.modules.imagemagick_utils")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_magick() -> str:
    """Locate the ImageMagick `magick` binary."""
    # Try 'magick' first (ImageMagick 7), then 'convert' (legacy)
    for cmd in ("magick", "convert"):
        try:
            result = subprocess.run(
                [cmd, "--version"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                return cmd
        except FileNotFoundError:
            continue
    raise RuntimeError(
        "ImageMagick not found. Please install ImageMagick 7+ "
        "and ensure 'magick' is on your PATH."
    )


def get_imagemagick_version() -> str:
    """Return the ImageMagick version string (short form, e.g. '7.1.1-43')."""
    import re
    cmd = _find_magick()
    try:
        result = subprocess.run(
            [cmd, "--version"],
            capture_output=True, text=True, timeout=10
        )
        first_line = result.stdout.strip().split("\n")[0]
        # Extract version number from e.g. "Version: ImageMagick 7.1.1-43 Q16-HDRI ..."
        m = re.search(r"(\d+\.\d+\.\d+[-.\d]*)", first_line)
        return m.group(1) if m else first_line
    except Exception as e:
        return f"Unknown ({e})"


# ---------------------------------------------------------------------------
# Quality Estimation
# ---------------------------------------------------------------------------

def estimate_quality(
    image_data: bytes,
    format_hint: str = "jpg",
) -> int:
    """
    Estimate the compression quality of an image using ImageMagick.

    The image is first converted to JPEG (since quality estimation is
    DCT-based and only meaningful for JPEG data), then `identify -verbose`
    is used to extract the `Quality:` field.

    Args:
        image_data: Raw image file bytes.
        format_hint: Original format hint (jpg, png, heic, etc.).

    Returns:
        Estimated quality as an integer 0-100.
        Returns 95 as a fallback for lossless sources or errors.
    """
    magick = _find_magick()
    tmp_dir = tempfile.mkdtemp(prefix="roi_magick_")

    try:
        # Step 1: write the source image to disk
        ext = format_hint.lower().replace("jpeg", "jpg")
        if ext not in ("jpg", "png", "heic", "heif"):
            ext = "jpg"
        src_path = os.path.join(tmp_dir, f"source.{ext}")
        with open(src_path, "wb") as f:
            f.write(image_data)

        # Step 2: convert to JPEG for quality estimation
        if ext not in ("jpg", "jpeg"):
            jpg_path = os.path.join(tmp_dir, "source_converted.jpg")
            # Use quality 100 so we don't add extra compression artifacts;
            # the resulting JPEG will still carry the quality fingerprint
            # of the original data re-encoded losslessly-ish.
            convert_args = [magick]
            if magick == "magick":
                convert_args.append("convert")
            convert_args += [src_path, "-quality", "100", jpg_path]
            subprocess.run(convert_args, capture_output=True, timeout=30)
        else:
            jpg_path = src_path

        # Step 3: identify quality
        identify_args = [magick]
        if magick == "magick":
            identify_args.append("identify")
        identify_args += ["-verbose", jpg_path]

        result = subprocess.run(
            identify_args,
            capture_output=True, text=True, timeout=30
        )

        # Parse Quality: line
        for line in result.stdout.split("\n"):
            stripped = line.strip()
            if stripped.startswith("Quality:"):
                try:
                    quality = int(stripped.split(":")[1].strip())
                    quality = max(0, min(100, quality))
                    logger.info(f"ImageMagick estimated quality: {quality}")
                    return quality
                except (ValueError, IndexError):
                    pass

        # If no quality line found (e.g. PNG→JPG at q100), assume high quality
        logger.info("No Quality: field found — defaulting to 95 (lossless source)")
        return 95

    except Exception as e:
        logger.warning(f"ImageMagick quality estimation failed: {e}. Defaulting to 95.")
        return 95

    finally:
        # Cleanup temp files
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def estimate_quality_from_array(
    image_bgr: np.ndarray,
    quality: int = 95,
) -> int:
    """
    Estimate quality from an in-memory BGR numpy array.
    Encodes to JPEG at the given quality first, then runs estimation.

    This is useful when only the decoded array is available.
    """
    success, buf = cv2.imencode(
        ".jpg", image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not success:
        return 95
    return estimate_quality(buf.tobytes(), format_hint="jpg")


# ---------------------------------------------------------------------------
# SSIM Calculation via ImageMagick
# ---------------------------------------------------------------------------

def compute_ssim(
    original_data: bytes,
    compressed_data: bytes,
    original_ext: str = "jpg",
    compressed_ext: str = "jpg",
) -> float:
    """
    Compute SSIM between two images using ImageMagick's native metric.

    Command: magick compare -metric SSIM original.jpg compressed.jpg null:

    The SSIM value is printed to stderr as a float in [0.0, 1.0].

    Args:
        original_data: Raw bytes of the original image.
        compressed_data: Raw bytes of the compressed image.
        original_ext: File extension for the original.
        compressed_ext: File extension for the compressed.

    Returns:
        SSIM between 0.0 and 1.0.
    """
    magick = _find_magick()
    tmp_dir = tempfile.mkdtemp(prefix="roi_ssim_")

    try:
        # Write both images
        orig_path = os.path.join(tmp_dir, f"original.{original_ext}")
        comp_path = os.path.join(tmp_dir, f"compressed.{compressed_ext}")

        with open(orig_path, "wb") as f:
            f.write(original_data)
        with open(comp_path, "wb") as f:
            f.write(compressed_data)

        # Build command
        compare_args = [magick]
        if magick == "magick":
            compare_args.append("compare")
        compare_args += [
            "-metric", "SSIM",
            orig_path, comp_path,
            "null:"
        ]

        result = subprocess.run(
            compare_args,
            capture_output=True, text=True, timeout=60
        )

        # SSIM is output to stderr
        output = result.stderr.strip()
        if not output:
            output = result.stdout.strip()

        # Parse the float value
        # ImageMagick outputs a single float, e.g. "0.934587"
        # Sometimes it may include parentheses like "0.934587 (0.934587)"
        match = re.search(r"[\d.]+", output)
        if match:
            ssim_val = float(match.group())
            # Ensure it's in [0, 1]
            ssim_val = max(0.0, min(1.0, ssim_val))
            logger.info(f"ImageMagick SSIM: {ssim_val:.6f}")
            return ssim_val

        logger.warning(f"Could not parse SSIM from ImageMagick output: '{output}'")
        return 0.0

    except Exception as e:
        logger.warning(f"ImageMagick SSIM calculation failed: {e}")
        return 0.0

    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def compute_ssim_from_arrays(
    original_bgr: np.ndarray,
    compressed_bgr: np.ndarray,
    quality: int = 95,
) -> float:
    """
    Compute SSIM from two BGR numpy arrays.
    Encodes both to JPEG first, then uses ImageMagick.

    Args:
        original_bgr: Original image as BGR numpy array.
        compressed_bgr: Compressed image as BGR numpy array.
        quality: JPEG encoding quality for the temp files.

    Returns:
        SSIM between 0.0 and 1.0.
    """
    ok1, buf1 = cv2.imencode(
        ".jpg", original_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    ok2, buf2 = cv2.imencode(
        ".jpg", compressed_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok1 or not ok2:
        logger.warning("Failed to encode arrays for SSIM — returning 0.0")
        return 0.0

    return compute_ssim(
        buf1.tobytes(), buf2.tobytes(),
        original_ext="jpg", compressed_ext="jpg"
    )
