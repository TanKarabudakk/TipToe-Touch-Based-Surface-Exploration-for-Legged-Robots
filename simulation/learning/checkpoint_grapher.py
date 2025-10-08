"""Plot walkability training checkpoints across runs.

This utility scans the archive directory created by the training scripts,
loads the stored metadata (thresholds, accuracy, feature summaries), and
renders a set of diagnostic plots so you can track progress over time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from .ml_LSTM_walkability import DEFAULT_CHECKPOINT
except ImportError:
    try:
        from ml_LSTM_walkability import DEFAULT_CHECKPOINT  # type: ignore
    except ImportError:
        DEFAULT_CHECKPOINT = None  # type: ignore


@dataclass(frozen=True)
class RunRecord:
    path: Path
    timestamp: str
    mu_min: Optional[float]
    slip_speed: Optional[float]
    test_accuracy: Optional[float]
    train_loss_final: Optional[float]
    feature_summary: Dict[str, float]


def _derive_archive_dir(checkpoint_path: Path) -> Path:
    """Return the directory that holds archived checkpoints for this run."""

    return checkpoint_path.parent / "archive" / checkpoint_path.stem


def _parse_timestamp(checkpoint: Dict, fallback: str) -> str:
    ts = checkpoint.get("run_timestamp")
    if isinstance(ts, str) and ts:
        return ts
    return fallback


def load_checkpoint_history(
    checkpoint_path: Path,
    archive_dir: Optional[Path] = None,
) -> List[RunRecord]:
    """Collect and sort checkpoints for plotting."""

    if archive_dir is None:
        archive_dir = _derive_archive_dir(checkpoint_path)

    files: List[Path] = []
    if archive_dir.exists():
        files.extend(sorted(archive_dir.glob("*.pt")))
    if checkpoint_path.exists():
        files.append(checkpoint_path)

    if not files:
        raise FileNotFoundError(
            f"No checkpoints found. Checked archive {archive_dir} and {checkpoint_path}"
        )

    records: List[RunRecord] = []
    for file_path in files:
        try:
            checkpoint = torch.load(file_path, map_location="cpu", weights_only=False)
        except Exception as exc:  # pragma: no cover - informative logging
            print(f"Skipping {file_path} (failed to load): {exc}")
            continue

        timestamp = _parse_timestamp(checkpoint, fallback=file_path.stem.split("-")[-1])
        losses = checkpoint.get("train_loss_history") or []
        final_loss = float(losses[-1]) if losses else None
        records.append(
            RunRecord(
                path=file_path,
                timestamp=timestamp,
                mu_min=checkpoint.get("recommended_mu_min"),
                slip_speed=checkpoint.get("recommended_slip_speed_max"),
                test_accuracy=checkpoint.get("test_accuracy"),
                train_loss_final=final_loss,
                feature_summary=checkpoint.get("feature_summary") or {},
            )
        )

    records.sort(key=lambda rec: rec.timestamp)
    # Deduplicate identical paths (latest checkpoint may also live in archive)
    unique: Dict[Path, RunRecord] = {rec.path: rec for rec in records}
    return list(unique.values())


def _series_from(records: List[RunRecord], key: str) -> np.ndarray:
    data: List[float] = []
    for record in records:
        value = getattr(record, key)
        data.append(float(value) if value is not None else np.nan)
    return np.asarray(data, dtype=np.float32)


def _summary_series(records: List[RunRecord], key: str) -> np.ndarray:
    data: List[float] = []
    for record in records:
        summary = record.feature_summary
        value = summary.get(key) if summary else None
        data.append(float(value) if value is not None else np.nan)
    return np.asarray(data, dtype=np.float32)


def plot_checkpoint_history(records: List[RunRecord], title: str | None = None) -> None:
    if not records:
        print("No checkpoint records to plot.")
        return

    runs = np.arange(1, len(records) + 1)
    labels = [record.timestamp for record in records]

    mu_series = _series_from(records, "mu_min")
    slip_series = _series_from(records, "slip_speed")
    accuracy_series = _series_from(records, "test_accuracy") * 100.0
    loss_series = _series_from(records, "train_loss_final")
    fn_mean = _summary_series(records, "fn_mean")
    ft_mean = _summary_series(records, "ft_mean")
    lin_speed = _summary_series(records, "lin_speed_mean")
    ang_speed = _summary_series(records, "ang_speed_mean")

    fig, axes = plt.subplots(3, 1, figsize=(11, 13), sharex=True)
    if title:
        fig.suptitle(title, fontsize=14)

    # Threshold evolution
    ax = axes[0]
    ax.plot(runs, mu_series, marker="o", label="mu_min")
    ax.plot(runs, slip_series, marker="s", label="slip_speed_max")
    ax.set_ylabel("Threshold value")
    ax.set_title("Recommended walkability thresholds per run")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    # Model performance
    ax = axes[1]
    ax.plot(runs, accuracy_series, marker="o", color="#1f77b4", label="Test accuracy (%)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")

    ax_loss = ax.twinx()
    ax_loss.plot(runs, loss_series, marker="^", color="#ff7f0e", label="Final train loss")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(loc="upper right")
    ax.set_title("Evaluation metrics")

    # Force and velocity summaries
    ax = axes[2]
    ax.plot(runs, fn_mean, marker="o", label="fn_mean (N)")
    ax.plot(runs, ft_mean, marker="s", label="ft_mean (N)")
    ax.set_ylabel("Force (N)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")

    ax_vel = ax.twinx()
    ax_vel.plot(runs, lin_speed, marker="o", color="#2ca02c", label="lin_speed_mean (m/s)")
    ax_vel.plot(runs, ang_speed, marker="^", color="#d62728", label="ang_speed_mean (rad/s)")
    ax_vel.set_ylabel("Speed")
    ax_vel.legend(loc="upper right")
    ax.set_title("Force and base velocity statistics")

    axes[-1].set_xlabel("Run index")
    axes[-1].set_xticks(runs)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.97))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot archived walkability checkpoints across runs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the latest checkpoint file (used to locate archive directory).",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Explicit archive directory containing per-run checkpoints.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the figure (PNG, PDF, ...).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional custom title for the figure.",
    )

    args = parser.parse_args()
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        raise SystemExit("Please supply --checkpoint so the script can locate checkpoints.")

    records = load_checkpoint_history(
        checkpoint_path=checkpoint_path,
        archive_dir=args.archive_dir,
    )
    plot_checkpoint_history(records, title=args.title)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, bbox_inches="tight")
        print(f"Saved figure to {args.output}")

    plt.show()


if __name__ == "__main__":
    main()
