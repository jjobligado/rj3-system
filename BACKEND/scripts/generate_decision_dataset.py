"""
Synthetic Decision Dataset Generator

Generates a synthetic training dataset for MLP and Random Forest
decision models. No real images needed - simulates how the system
should behave with real-world data.

Features (inputs):
- importance_score, area_percentage, edge_complexity, color_variance,
  num_objects, avg_confidence, is_background, region_type_encoded,
  estimated_original_quality

Label (output):
- target_quality (never exceeds estimated_original_quality)

Usage:
    python scripts/generate_decision_dataset.py
"""

import sys
import csv
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

NUM_SAMPLES = 10000
OUTPUT_FILE = DATA_DIR / "decision_training_data.csv"

FEATURE_NAMES = [
    "importance_score",
    "area_percentage",
    "edge_complexity",
    "color_variance",
    "num_objects",
    "avg_confidence",
    "is_background",
    "region_type_encoded",
    "estimated_original_quality",
]

LABEL_NAME = "target_quality"


def compute_target_quality(
    importance: float,
    area_pct: float,
    edge_complexity: float,
    color_variance: float,
    is_background: bool,
    estimated_quality: int,
) -> int:
    """
    Simplified quality assignment.

    Rules:
    1. ROI (foreground): deduct 10% from estimated quality → estimated_quality × 0.9
    2. RONI (background): deduct 30% from estimated quality → estimated_quality × 0.7
    3. Always floor, minimum 1
    4. All ROI regions are treated the same regardless of importance/complexity
    """
    import math

    if is_background:
        raw = estimated_quality * 0.7
    else:
        raw = estimated_quality * 0.9

    if raw < 1:
        return max(1, math.ceil(raw))
    return max(1, math.floor(raw))


def generate_dataset() -> list:
    """Generate synthetic training samples."""
    samples = []

    for _ in range(NUM_SAMPLES):
        # Is this a background region or ROI?
        is_bg = random.random() < 0.35  # ~35% background samples

        if is_bg:
            importance = 0.0
            num_objects = 0
            avg_confidence = 0.0
            region_type = 2  # background
            is_background = 1.0
        else:
            importance = random.uniform(0.3, 1.0)
            num_objects = random.randint(1, 5)
            avg_confidence = random.uniform(0.3, 0.99)
            region_type = random.choice([0, 1])  # object or quadtree_cell
            is_background = 0.0

        area_pct = random.uniform(0.01, 0.6)
        edge_complexity = random.uniform(0.0, 1.0)
        color_variance = random.uniform(0.0, 1.0)

        # Estimated original quality: simulate real-world JPEG quality range
        estimated_quality = random.choice(
            list(range(60, 101))  # Majority of real images are Q60-Q100
        )
        # Add some low-quality images
        if random.random() < 0.15:
            estimated_quality = random.randint(30, 60)

        target_quality = compute_target_quality(
            importance, area_pct, edge_complexity, color_variance,
            bool(is_bg), estimated_quality
        )

        samples.append({
            "importance_score": round(importance, 4),
            "area_percentage": round(area_pct, 4),
            "edge_complexity": round(edge_complexity, 4),
            "color_variance": round(color_variance, 4),
            "num_objects": num_objects,
            "avg_confidence": round(avg_confidence, 4),
            "is_background": is_background,
            "region_type_encoded": float(region_type),
            "estimated_original_quality": estimated_quality,
            LABEL_NAME: target_quality,
        })

    return samples


def main():
    print("=" * 60)
    print("Decision Dataset Generator - Synthetic Training Data")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating {NUM_SAMPLES} synthetic samples...")
    samples = generate_dataset()

    # Write CSV
    fieldnames = FEATURE_NAMES + [LABEL_NAME]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(samples)

    print(f"[OK] Dataset saved to: {OUTPUT_FILE}")
    print(f"    Samples: {len(samples)}")
    print(f"    Features: {len(FEATURE_NAMES)}")

    # Stats
    qualities = [s[LABEL_NAME] for s in samples]
    bg_count = sum(1 for s in samples if s["is_background"] == 1.0)
    print(f"    Background samples: {bg_count} ({bg_count/len(samples)*100:.1f}%)")
    print(f"    ROI samples: {len(samples) - bg_count} ({(len(samples)-bg_count)/len(samples)*100:.1f}%)")
    print(f"    Quality range: [{min(qualities)}, {max(qualities)}]")
    print(f"    Quality mean: {sum(qualities)/len(qualities):.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
