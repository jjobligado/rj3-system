"""
Decision Model Training Script

Trains both MLP (PyTorch) and Random Forest (scikit-learn) models
on the synthetic decision dataset.

Usage:
    python scripts/generate_decision_dataset.py   # Generate data first
    python scripts/train_decision_models.py        # Then train
"""

import sys
import csv
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_PATH = DATA_DIR / "decision_training_data.csv"

FEATURE_NAMES = [
    "importance_score",
    "area_percentage",
    "edge_complexity",
    "color_variance",
    "num_objects",
    "avg_confidence",
    "is_background",
    "region_type_encoded",
]


def load_dataset(path: Path):
    """Load CSV dataset, return features X and labels y."""
    X, y = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [float(row[name]) for name in FEATURE_NAMES]
            label = float(row["target_quality"])
            X.append(features)
            y.append(label)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_mlp(X_train, y_train, X_test, y_test):
    """Train PyTorch MLP model."""
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    print("\n-- Training MLP (PyTorch) --")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Normalize target to [0, 1] range (quality 1→0, 100→1)
    y_train_norm = (y_train - 1) / 99.0
    y_test_norm = (y_test - 1) / 99.0

    # Create DataLoader
    train_ds = TensorDataset(
        torch.from_numpy(X_train).to(device),
        torch.from_numpy(y_train_norm).unsqueeze(1).to(device),
    )
    loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    # Model (same architecture as DecisionMLP in algorithms/decision/mlp.py)
    model = nn.Sequential(
        nn.Linear(len(FEATURE_NAMES), 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    # Train
    epochs = 100
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            avg_loss = epoch_loss / len(loader)
            print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).to(device)
        y_pred_norm = model(X_test_t).cpu().numpy().flatten()

    y_pred = y_pred_norm * 99 + 1
    mae = float(np.mean(np.abs(y_test - y_pred)))
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    print(f"  MAE: {mae:.2f}")
    print(f"  R²:  {r2:.4f}")

    # Save as DecisionMLP state_dict (keys include 'network.' prefix)
    from backend.modules.algorithms.decision.mlp import DecisionMLP
    mlp_model = DecisionMLP(input_size=len(FEATURE_NAMES))
    # Copy weights from the trained sequential model into the wrapper
    mlp_model.network.load_state_dict(model.state_dict())

    save_path = MODELS_DIR / "decision_mlp.pth"
    # Save the full DecisionMLP state_dict so keys are "network.0.weight" etc.
    torch.save(mlp_model.state_dict(), save_path)
    print(f"  [OK] Saved to: {save_path}")

    return mae, r2


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train scikit-learn Random Forest model."""
    print("\n-- Training Random Forest (scikit-learn) --")

    from sklearn.ensemble import RandomForestRegressor
    import joblib

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )

    print("  Training...")
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = float(np.mean(np.abs(y_test - y_pred)))
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    print(f"  MAE: {mae:.2f}")
    print(f"  R²:  {r2:.4f}")

    # Feature importance
    importances = model.feature_importances_
    print("  Feature importances:")
    for name, imp in sorted(
        zip(FEATURE_NAMES, importances), key=lambda x: -x[1]
    ):
        print(f"    {name}: {imp:.4f}")

    # Save
    save_path = MODELS_DIR / "decision_rf.joblib"
    joblib.dump(model, save_path)
    print(f"  [OK] Saved to: {save_path}")

    return mae, r2


def main():
    print("=" * 60)
    print("Decision Model Training")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"[X] Dataset not found: {DATASET_PATH}")
        print("    Run: python scripts/generate_decision_dataset.py")
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading dataset from: {DATASET_PATH}")
    X, y = load_dataset(DATASET_PATH)
    print(f"Loaded {len(X)} samples with {X.shape[1]} features")

    # Train/test split (80/20)
    split = int(len(X) * 0.8)
    indices = np.random.permutation(len(X))
    X_train, y_train = X[indices[:split]], y[indices[:split]]
    X_test, y_test = X[indices[split:]], y[indices[split:]]
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Train MLP
    mlp_mae, mlp_r2 = train_mlp(X_train, y_train, X_test, y_test)

    # Train Random Forest
    rf_mae, rf_r2 = train_random_forest(X_train, y_train, X_test, y_test)

    # Summary
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    print(f"  MLP:           MAE={mlp_mae:.2f}, R²={mlp_r2:.4f}")
    print(f"  Random Forest: MAE={rf_mae:.2f}, R²={rf_r2:.4f}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
