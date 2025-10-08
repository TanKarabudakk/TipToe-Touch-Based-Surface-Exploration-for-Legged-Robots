from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

try:
    from .threshold_utils import compute_walkable_thresholds
except ImportError:  # Script executed directly
    import sys
    _ML_DIR = Path(__file__).resolve().parent
    if str(_ML_DIR) not in sys.path:
        sys.path.append(str(_ML_DIR))
    from threshold_utils import compute_walkable_thresholds

try:
    from .ml_LSTM_walkability import (
        DEFAULT_DATASET,
        load_walkability_sequences,
        pad_or_trim,
        summarize_feature_stats,
    )
except ImportError:
    import sys
    from pathlib import Path

    _ML_MODULE_ROOT = Path(__file__).resolve().parent
    if str(_ML_MODULE_ROOT) not in sys.path:
        sys.path.append(str(_ML_MODULE_ROOT))
    from ml_LSTM_walkability import (
        DEFAULT_DATASET,
        load_walkability_sequences,
        pad_or_trim,
        summarize_feature_stats,
    )

try:
    from torch.serialization import add_safe_globals

    add_safe_globals([StandardScaler])
except (ImportError, AttributeError):
    pass


DEFAULT_MLP_CHECKPOINT = DEFAULT_DATASET.with_suffix(".mlp.ckpt.pt")


class WalkabilityMLP(nn.Module):
    """Two-layer ReLU MLP for walkability classification."""

    def __init__(self, input_size: int, hidden_sizes: Tuple[int, int] = (256, 128)) -> None:
        super().__init__()
        hidden1, hidden2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    dataset_path = Path(os.environ.get("WALKABILITY_DATASET", DEFAULT_DATASET))
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    sequences, labels = load_walkability_sequences(dataset_path)
    if not sequences:
        raise RuntimeError("No sequences loaded from dataset")

    default_window = 15
    window_size = int(os.environ.get("WALK_WINDOW", default_window))
    if window_size < 1:
        raise ValueError("Window size must be positive")

    feature_dim = sequences[0].shape[1]
    X_all = np.stack([pad_or_trim(seq, window_size) for seq in sequences])
    y_all = labels
    feature_summary = summarize_feature_stats(X_all)

    print(f"Loaded {len(X_all)} scratches from {dataset_path.name}")
    print(f"Window size: {window_size} | Feature dim: {feature_dim}")

    X_flat_time = X_all.reshape(-1, feature_dim)
    scaler = StandardScaler()
    X_scaled_time = scaler.fit_transform(X_flat_time).reshape(X_all.shape)

    X_flat = X_scaled_time.reshape(X_scaled_time.shape[0], -1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_flat,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    class_counts = np.bincount(y_train, minlength=2)
    class_weights = torch.tensor(
        [len(y_train) / (2.0 * count) for count in class_counts], dtype=torch.float32
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

    model = WalkabilityMLP(input_size=X_train_t.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    checkpoint_path = Path(os.environ.get("WALK_MLP_CHECKPOINT", DEFAULT_MLP_CHECKPOINT))
    resume = os.environ.get("WALK_RESUME", "1") != "0"
    if resume and checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            meta_ok = (
                checkpoint.get("input_size") == X_train_t.shape[1]
                and checkpoint.get("window_size") == window_size
                and checkpoint.get("feature_dim") == feature_dim
            )
            if meta_ok:
                model.load_state_dict(checkpoint["model_state"])
                opt_state = checkpoint.get("optimizer_state")
                if opt_state:
                    optimizer.load_state_dict(opt_state)
                scaler = checkpoint.get("scaler", scaler)
                print(f"Resumed weights from {checkpoint_path}")
            else:
                print("Checkpoint metadata mismatch; starting fresh.")
        except Exception as exc:
            print(f"Failed to load checkpoint {checkpoint_path}: {exc}")

    epochs = int(os.environ.get("WALK_EPOCHS", 30))
    epoch_losses: List[float] = []
    progress = tqdm(range(1, epochs + 1), desc="Training MLP", unit="epoch")
    for epoch in progress:
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            bs = batch_x.size(0)
            total_loss += loss.item() * bs
            seen += bs
        epoch_loss = total_loss / seen if seen else float("nan")
        epoch_losses.append(epoch_loss)
        progress.set_postfix(loss=f"{epoch_loss:.4f}")
    progress.close()

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(X_test_t), dim=1)
    accuracy = (preds == y_test_t).float().mean().item()
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, preds.numpy(), target_names=["not_walkable", "walkable"]))

    save_ckpt = os.environ.get("WALK_SAVE_CKPT", "1") != "0"
    if save_ckpt:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        run_timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        mu_thr, slip_thr, details = compute_walkable_thresholds(dataset_path)
        if mu_thr is not None or slip_thr is not None:
            mu_str = f"{mu_thr:.4f}" if mu_thr is not None else "n/a"
            slip_str = f"{slip_thr:.4f}" if slip_thr is not None else "n/a"
            print(
                "Recommended walkable thresholds "
                f"→ mu_min={mu_str}, slip_speed_max={slip_str}"
            )
        if details:
            def _fmt(value: float | None) -> str:
                return f"{value:.4f}" if value is not None else "n/a"

            print(
                "  details: "
                f"mu90_walkable={_fmt(details.get('mu_walkable'))} "
                f"mu90_not_walkable={_fmt(details.get('mu_not_walkable'))}"
            )
            print(
                "           slip_walkable="
                f"{_fmt(details.get('slip_walkable'))} "
                f"slip_not_walkable={_fmt(details.get('slip_not_walkable'))}"
            )
        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler": scaler,
            "feature_dim": feature_dim,
            "window_size": window_size,
            "input_size": X_train_t.shape[1],
            "label_names": ["not_walkable", "walkable"],
            "recommended_mu_min": mu_thr,
            "recommended_slip_speed_max": slip_thr,
            "threshold_details": details,
            "train_loss_history": epoch_losses,
            "test_accuracy": accuracy,
            "feature_summary": feature_summary,
            "run_timestamp": run_timestamp,
            "dataset_path": str(dataset_path),
        }
        torch.save(payload, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
        archive_root = checkpoint_path.parent / "archive" / checkpoint_path.stem
        archive_root.mkdir(parents=True, exist_ok=True)
        archive_path = archive_root / f"{checkpoint_path.stem}-{run_timestamp}.pt"
        torch.save(payload, archive_path)
        print(f"Archived checkpoint copy to {archive_path}")


if __name__ == "__main__":
    main()
