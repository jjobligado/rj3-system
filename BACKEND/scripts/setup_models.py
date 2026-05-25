"""
Model Setup Script for ROI Compression System

Downloads and verifies all required model files:
- YOLOv11n-seg.pt (should already exist)
- YOLOv8n-seg.pt (download from Ultralytics if missing)
- Checks scikit-learn availability for Random Forest

Usage:
    python scripts/setup_models.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"


def ensure_models_dir():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Setup] Models directory: {MODELS_DIR}")


def check_yolov11n():
    path = MODELS_DIR / "yolov11n-seg.pt"
    if path.exists():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[OK] YOLOv11n-seg.pt found ({size_mb:.1f} MB)")
        return True
    else:
        print(f"[X] YOLOv11n-seg.pt NOT found at {path}")
        print("    Please download it manually or copy it to the models/ directory.")
        return False


def download_yolov8n():
    path = MODELS_DIR / "yolov8n-seg.pt"
    if path.exists():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[OK] YOLOv8n-seg.pt already exists ({size_mb:.1f} MB)")
        return True

    print("[v] Downloading YOLOv8n-seg.pt from Ultralytics...")
    try:
        from ultralytics import YOLO

        # Ultralytics auto-downloads when model name is given
        model = YOLO("yolov8n-seg.pt")

        # The model is downloaded to a cache; copy to our models dir
        import shutil
        cache_path = Path(model.ckpt_path) if hasattr(model, "ckpt_path") else None

        if cache_path and cache_path.exists():
            shutil.copy2(cache_path, path)
            print(f"[OK] YOLOv8n-seg.pt downloaded to {path}")
        else:
            # Fallback: Ultralytics may store it in CWD
            cwd_candidate = Path("yolov8n-seg.pt")
            if cwd_candidate.exists():
                shutil.move(str(cwd_candidate), str(path))
                print(f"[OK] YOLOv8n-seg.pt moved to {path}")
            else:
                # Try to just save from the loaded model
                # The model download should have put it somewhere accessible
                print(f"[!] Model downloaded but could not locate file.")
                print(f"    Looking for it in common locations...")

                # Check common ultralytics cache locations
                import os
                for search_dir in [
                    Path.home() / ".cache" / "ultralytics",
                    Path.home() / "AppData" / "Local" / "ultralytics",
                    Path("runs"),
                ]:
                    if search_dir.exists():
                        for f in search_dir.rglob("yolov8n-seg.pt"):
                            shutil.copy2(f, path)
                            print(f"[OK] Found and copied from {f}")
                            return True

                # Last resort: re-download directly
                print(f"[!] Trying direct download...")
                import urllib.request
                url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt"
                urllib.request.urlretrieve(url, str(path))
                if path.exists():
                    print(f"[OK] Downloaded YOLOv8n-seg.pt directly")
                    return True

        return path.exists()

    except Exception as e:
        print(f"[X] Failed to download YOLOv8n-seg.pt: {e}")
        print("    Try: pip install ultralytics && yolo predict model=yolov8n-seg.pt")
        return False


def check_sklearn():
    try:
        import sklearn
        print(f"[OK] scikit-learn {sklearn.__version__} available (for Random Forest)")
        return True
    except ImportError:
        print("[X] scikit-learn NOT installed")
        print("    Install: pip install scikit-learn>=1.2.0")
        return False


def check_joblib():
    try:
        import joblib
        print(f"[OK] joblib available (for RF model serialization)")
        return True
    except ImportError:
        print("[X] joblib NOT installed")
        print("    Install: pip install joblib>=1.2.0")
        return False


def main():
    print("=" * 60)
    print("ROI Compression System - Model Setup")
    print("=" * 60)

    ensure_models_dir()
    print()

    results = []
    print("-- Segmentation Models --")
    results.append(("YOLOv11n-seg", check_yolov11n()))
    results.append(("YOLOv8n-seg", download_yolov8n()))
    print()

    print("-- Decision Dependencies --")
    results.append(("scikit-learn", check_sklearn()))
    results.append(("joblib", check_joblib()))
    print()

    # Check for trained decision models
    print("-- Decision Models (Optional) --")
    mlp_path = MODELS_DIR / "decision_mlp.pth"
    rf_path = MODELS_DIR / "decision_rf.joblib"

    if mlp_path.exists():
        print(f"[OK] MLP model found: {mlp_path}")
    else:
        print(f"[i] MLP model not found. System will use heuristic defaults.")
        print(f"    Train with: python scripts/train_decision_models.py")

    if rf_path.exists():
        print(f"[OK] Random Forest model found: {rf_path}")
    else:
        print(f"[i] RF model not found. System will use heuristic defaults.")
        print(f"    Train with: python scripts/train_decision_models.py")

    print()
    print("=" * 60)
    all_ok = all(ok for _, ok in results)
    if all_ok:
        print("All required components are ready! OK")
    else:
        failed = [name for name, ok in results if not ok]
        print(f"Missing components: {', '.join(failed)}")
        print("Please resolve the issues above before running the system.")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
