from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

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
    _MODULE_DIR = Path(__file__).resolve().parent
    if str(_MODULE_DIR) not in sys.path:
        sys.path.append(str(_MODULE_DIR))
    from threshold_utils import compute_walkable_thresholds
try:
    from torch.serialization import add_safe_globals

    add_safe_globals([StandardScaler])  # allow trusted scaler to be unpickled
except (ImportError, AttributeError):
    pass


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "datasets" / "walkability" / "walkability_dataset.jsonl"
DEFAULT_CHECKPOINT = DEFAULT_DATASET.with_suffix(".ckpt.pt")


def _extract_step_features(step: dict) -> List[float]:
    """Return the per-step feature vector used for learning."""

    lin = step.get("base_lin_vel", (0.0, 0.0, 0.0))
    ang = step.get("base_ang_vel", (0.0, 0.0, 0.0))
    return [
        float(step.get("mu", 0.0)),
        float(step.get("slip", 0.0)),
        1.0 if step.get("accepted", False) else 0.0,
        float(step.get("fn", 0.0) or 0.0),
        float(step.get("ft", 0.0) or 0.0),
        float(lin[0]),
        float(lin[1]),
        float(lin[2]),
        float(ang[0]),
        float(ang[1]),
        float(ang[2]),
    ]


def load_walkability_sequences(jsonl_path: Path) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load scratch sequences and labels from a walkability JSONL dataset."""

    sequences: List[np.ndarray] = []
    labels: List[int] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            steps = record.get("steps", [])
            if not steps:
                continue
            seq = np.asarray([_extract_step_features(step) for step in steps], dtype=np.float32)
            sequences.append(seq)
            labels.append(1 if record.get("result", {}).get("walkable", False) else 0)
    return sequences, np.asarray(labels, dtype=np.int64)


def pad_or_trim(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Ensure each sequence has exactly ``target_len`` steps."""

    if seq.shape[0] == target_len:
        return seq
    if seq.shape[0] > target_len:
        return seq[-target_len:]
    pad_rows = target_len - seq.shape[0]
    pad = np.repeat(seq[-1][None, :], pad_rows, axis=0)
    return np.vstack([seq, pad])


def summarize_feature_stats(sequences: np.ndarray) -> dict:
    """Compute aggregate statistics used for checkpoint visualization."""

    if sequences.ndim != 3 or sequences.shape[2] < 11:
        return {}

    fn = sequences[:, :, 3]
    ft = sequences[:, :, 4]
    lin_vel = sequences[:, :, 5:8]
    ang_vel = sequences[:, :, 8:11]

    lin_speed = np.linalg.norm(lin_vel, axis=2)
    ang_speed = np.linalg.norm(ang_vel, axis=2)

    return {
        "fn_mean": float(fn.mean()),
        "fn_std": float(fn.std()),
        "ft_mean": float(ft.mean()),
        "ft_std": float(ft.std()),
        "lin_speed_mean": float(lin_speed.mean()),
        "lin_speed_std": float(lin_speed.std()),
        "ang_speed_mean": float(ang_speed.mean()),
        "ang_speed_std": float(ang_speed.std()),
    }


class WalkabilityLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(x)
        last = outputs[:, -1, :]
        return self.fc(last)


def main() -> None:
    dataset_path = Path(os.environ.get("WALKABILITY_DATASET", DEFAULT_DATASET))
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    # Load scratch sequences and binary labels from disk
    sequences, labels = load_walkability_sequences(dataset_path)
    if not sequences:
        raise RuntimeError("No sequences loaded from dataset")

    # Establish the time window used to crop/pad every scratch trajectory
    default_window = 15
    window_size = int(os.environ.get("WALK_WINDOW", default_window))
    if window_size < 1:
        raise ValueError("Window size must be positive")

    # Pack sequences into a dense tensor and extract feature dimensionality
    feature_dim = sequences[0].shape[1]
    X_all = np.stack([pad_or_trim(seq, window_size) for seq in sequences])
    y_all = labels
    feature_summary = summarize_feature_stats(X_all)

    print(f"Loaded {len(X_all)} scratches from {dataset_path.name}")
    print(f"Window size: {window_size} | Feature dim: {feature_dim}")
    print("Label distribution:", Counter(y_all))

    # Fit a scaler on the flattened time series and reshape back to [N, T, F]
    X_flat = X_all.reshape(-1, feature_dim)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat).reshape(X_all.shape)

    # Split into train/test folds for supervised learning and evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    # Compute per-class weights to offset potential imbalance
    class_counts = np.bincount(y_train, minlength=2)
    class_weights = torch.tensor(
        [len(y_train) / (2.0 * count) for count in class_counts], dtype=torch.float32
    )

    # Convert numpy arrays to tensors for PyTorch training/inference
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    # Standard minibatch loader with shuffling on the training split
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

    model = WalkabilityLSTM(input_size=feature_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    checkpoint_path = Path(os.environ.get("WALK_CHECKPOINT", DEFAULT_CHECKPOINT))
    resume = os.environ.get("WALK_RESUME", "1") != "0"
    if resume and checkpoint_path.exists():
        # Attempt to warm-start from an earlier run; only keep if meta matches
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            meta_ok = (
                checkpoint.get("feature_dim") == feature_dim
                and checkpoint.get("window_size") == window_size
            )
            if meta_ok:
                model.load_state_dict(checkpoint["model_state"])
                opt_state = checkpoint.get("optimizer_state")
                if opt_state:
                    optimizer.load_state_dict(opt_state)
                print(f"Resumed weights from {checkpoint_path}")
            else:
                print(
                    "Checkpoint metadata mismatch (feature_dim/window_size); starting fresh."
                )
        except Exception as exc:
            print(f"Failed to load checkpoint {checkpoint_path}: {exc}")

    # Main optimization loop; treat each invocation as another round of training
    epochs = int(os.environ.get("WALK_EPOCHS", 30))
    epoch_losses: List[float] = []
    progress = tqdm(range(1, epochs + 1), desc="Training LSTM", unit="epoch")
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

    # Optionally snapshot artefacts so the next run can resume
    save_ckpt = os.environ.get("WALK_SAVE_CKPT", "1") != "0"
    if save_ckpt:
        # Persist the model, optimizer, and scaler for the next session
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
            "model_state": model.state_dict(), # all weight matrices and biases in the LSTM
            "optimizer_state": optimizer.state_dict(), # momentum terms for Adam so another training run can continue right where it stopped
            "scaler": scaler, # the StandardScaler that was fitted on the dataset to normalize inputs, so inference can reproduce the exact same feature scaling
            "feature_dim": feature_dim, # number of features per time step
            "window_size": window_size, # window size of the run
            "label_names": ["not_walkable", "walkable"], # there are a total of 2 classes we use in this case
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
