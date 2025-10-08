"""Overlay smoothed contact forces or torques for multiple terrain datasets.

This script scans the local dataset directory (or ``QUAD_PYMPC_DATA_DIR`` if set),
loads the requested HDF5 sampler files, and plots the summed XYZ forces or
torques for each material on a shared set of axes. The output curves are
smoothed with a Savitzky–Golay filter by default (window 51, order 3). Pass
``--savgol-window 0`` to disable smoothing or tweak the filter parameters as
needed.

Usage (from repo root)::

    python simulation/learning/grapher.py --dataset recordings/contact_forces
    python simulation/learning/grapher.py --datasets recordings/contact_forces recordings/qvel recordings/tau_ctrl_setpoint

By default, every available ``*_samp.h5`` file in the dataset directory is
included. Supply ``--materials`` to restrict the plot to specific surfaces.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import h5py
import matplotlib.pyplot as plt
import numpy as np
try:
    from scipy.signal import savgol_filter
except Exception as e:
    savgol_filter = None


@dataclass(frozen=True)
class DatasetView:
    key: str
    title: str
    axis_labels: List[str]
    summarizer: Callable[[np.ndarray], np.ndarray]


def _summarize_vector_groups(
    data: np.ndarray, groups: int, reducer: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array with shape [steps, channels], got {data.shape}")

    steps, width = data.shape
    if width % groups != 0:
        raise ValueError(
            f"Dataset width {width} cannot be reshaped into {groups} groups."
        )

    components = width // groups
    if components != 3:
        raise ValueError(
            f"Expected 3 components per group after reshaping, got {components}."
        )

    reshaped = data.reshape(steps, groups, components)
    return reducer(reshaped)


def summarize_contact_forces(data: np.ndarray) -> np.ndarray:
    return _summarize_vector_groups(data, groups=4, reducer=lambda arr: arr.sum(axis=1))


def summarize_torques(data: np.ndarray) -> np.ndarray:
    return _summarize_vector_groups(data, groups=4, reducer=lambda arr: arr.sum(axis=1))


def summarize_qvel(data: np.ndarray) -> np.ndarray:
    groups = data.shape[1] // 3
    return _summarize_vector_groups(data, groups=groups, reducer=lambda arr: arr.mean(axis=1))


DATASET_VIEWS: Dict[str, DatasetView] = {
    "recordings/contact_forces": DatasetView(
        key="recordings/contact_forces",
        title="Total Contact Forces per Axis",
        axis_labels=["Fx", "Fy", "Fz"],
        summarizer=summarize_contact_forces,
    ),
    "recordings/tau_ctrl_setpoint": DatasetView(
        key="recordings/tau_ctrl_setpoint",
        title="Total Commanded Torques per Axis",
        axis_labels=["Tx", "Ty", "Tz"],
        summarizer=summarize_torques,
    ),
    "recordings/qvel": DatasetView(
        key="recordings/qvel",
        title="Average Joint Velocities per Axis",
        axis_labels=["qdot_x", "qdot_y", "qdot_z"],
        summarizer=summarize_qvel,
    ),
}


def resolve_data_directory() -> Path:
    """Locate the directory containing the H5 sampler files."""

    candidates: List[Path] = []

    env_data_dir = os.environ.get("QUAD_PYMPC_DATA_DIR")
    if env_data_dir:
        candidates.append(Path(env_data_dir).expanduser())

    script_dir = Path(__file__).resolve().parent
    candidates.append(script_dir)
    candidates.append(Path("~/Desktop/H5_Viewer").expanduser())

    for candidate in candidates:
        if candidate.exists():
            return candidate

    search_paths = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate dataset directory. Checked: " + search_paths
    )


def find_material_files(data_dir: Path, materials: Iterable[str] | None) -> List[Path]:
    """Return a list of dataset files matching the requested materials."""

    if materials:
        files: List[Path] = []
        for material in materials:
            matches = sorted(data_dir.glob(f"*{material}*_samp.h5"))
            if not matches:
                raise FileNotFoundError(
                    f"No dataset matching '{material}' found in {data_dir}"
                )
            files.append(matches[0])
        return files

    files = sorted(data_dir.glob("*_samp.h5"))
    if not files:
        raise FileNotFoundError(
            f"No sampler files found in {data_dir}. Expected names like ep=*_samp.h5"
        )
    return files


def load_time_series(
    file_path: Path,
    dataset: str,
    time_dataset: str,
    max_samples: int | None,
) -> Dict[str, np.ndarray]:
    """Load time and dataset arrays from an H5 sampler file."""

    with h5py.File(file_path, "r") as f:
        time = np.squeeze(f[time_dataset][:])
        data = f[dataset][0]

    if max_samples is not None:
        time = time[:max_samples]
        data = data[:max_samples]

    return {"time": time, "data": data}

def extract_material_label(file_path: Path) -> str:
    """Convert a dataset filename to a compact material label."""

    stem = file_path.stem
    if "_samp" in stem:
        stem = stem.split("_samp")[0]
    return stem.split("_")[-1]


def plot_overlay(
    series: List[Dict[str, np.ndarray]],
    labels: List[str],
    view: DatasetView,
    savgol_opts: Dict[str, int | float | str] | None = None,
) -> None:
    """Render a figure overlaying surfaces for a given dataset view."""

    if not series:
        print("Nothing to plot.")
        return

    min_len = min(item["time"].shape[0] for item in series)
    if min_len == 0:
        print("Datasets contain no samples.")
        return
    if savgol_opts is not None:
        print(
            "Savitzky–Golay smoothing enabled with: "
            f"window_length={savgol_opts['window_length']}, "
            f"polyorder={savgol_opts['polyorder']}, "
            f"deriv={savgol_opts['deriv']}, delta={savgol_opts['delta']}, "
            f"mode={savgol_opts['mode']}"
        )

    axis_count = len(view.axis_labels)
    fig, axes = plt.subplots(
        axis_count,
        1,
        figsize=(14, 3.2 * axis_count),
        sharex=True,
    )
    if axis_count == 1:
        axes = [axes]

    for material_series, label in zip(series, labels):
        time = material_series["time"][:min_len]
        totals = view.summarizer(material_series["data"][:min_len])

        if totals.ndim != 2 or totals.shape[1] != axis_count:
            raise ValueError(
                f"Summarizer for {view.key} returned shape {totals.shape}, "
                f"expected (steps, {axis_count})."
            )

        if savgol_opts is not None:
            smoothed = np.empty_like(totals)
            for col in range(totals.shape[1]):
                smoothed[:, col] = savgol_filter(totals[:, col], **savgol_opts)
            totals = smoothed

        for axis_idx, axis_label in enumerate(view.axis_labels):
            axes[axis_idx].plot(
                time,
                totals[:, axis_idx],
                label=label,
                linewidth=1.1,
            )

        avg_totals = totals.mean(axis=0)
        print(
            f"Average {view.key} for {label}: "
            + ", ".join(
                f"{axis}={value:.3f}"
                for axis, value in zip(view.axis_labels, avg_totals)
            )
        )

    for axis_idx, axis_label in enumerate(view.axis_labels):
        axes[axis_idx].set_ylabel(axis_label)
        axes[axis_idx].grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time [s]")

    fig.suptitle(view.title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        "--datasets",
        dest="datasets",
        nargs="+",
        choices=list(DATASET_VIEWS.keys()),
        default=["recordings/contact_forces"],
        help="Dataset keys to plot (default: recordings/contact_forces)",
    )
    parser.add_argument(
        "--time-dataset",
        default="recordings/time",
        help="Dataset key providing the time column (default: recordings/time)",
    )
    parser.add_argument(
        "--materials",
        nargs="*",
        help="Optional list of material suffixes (e.g. grass sand wood)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Limit plots to the first N samples (default: all)",
    )

    # Savitzky-Golay filter parameters (enabled by default)
    parser.add_argument(
        "--savgol-window",
        type=int,
        default=51,
        help="Savitzky-Golay window length (odd int). Use 0 to disable (default: 51)",
    )
    parser.add_argument(
        "--savgol-polyorder",
        "--savgol-order",
        dest="savgol_polyorder",
        type=int,
        default=3,
        help="Savitzky-Golay polynomial/order (default: 3)",
    )
    parser.add_argument(
        "--savgol-deriv",
        type=int,
        default=0,
        help="Savitzky-Golay derivative order (default: 0)",
    )
    parser.add_argument(
        "--savgol-delta",
        type=float,
        default=1.0,
        help="Sample spacing used by Savitzky-Golay (default: 1.0)",
    )
    parser.add_argument(
        "--savgol-mode",
        choices=["interp", "nearest", "mirror", "wrap", "constant"],
        default="interp",
        help='Savitzky-Golay padding mode (default: "interp")',
    )
    return parser.parse_args()

def _prepare_savgol_opts(
    args: argparse.Namespace, min_len: int
) -> Dict[str, int | float | str] | None:
    """Return validated Savitzky–Golay options dict or None if disabled."""
    if args.savgol_window is None or args.savgol_window <= 0:
        return None
    if savgol_filter is None:
        raise ImportError(
            "scipy is required for Savitzky–Golay smoothing. "
            "Install with `pip install scipy` or disable smoothing "
            "by omitting --savgol-window."
        )

    # window must be odd and <= min_len
    window = args.savgol_window
    # cap to min_len
    window = min(window, max(1, min_len))
    # enforce odd
    if window % 2 == 0:
        window = max(1, window - 1)
    if window < 3:
        # If still too small for given polyorder, we'll adjust below.
        pass

    poly = args.savgol_polyorder
    if poly < 0:
        raise ValueError("--savgol-polyorder must be >= 0")
    # ensure window > poly
    if window <= poly:
        # bump window to the smallest odd > poly but ≤ min_len
        candidate = poly + 1 if (poly + 1) % 2 == 1 else poly + 2
        if candidate > min_len:
            raise ValueError(
                f"Not enough samples ({min_len}) to satisfy window>poly "
                f"(poly={poly}). Reduce --savgol-polyorder or disable smoothing."
            )
        window = candidate

    return dict(
        window_length=window,
        polyorder=poly,
        deriv=args.savgol_deriv,
        delta=args.savgol_delta,
        mode=args.savgol_mode,
    )

def main() -> None:
    args = parse_args()
    data_dir = resolve_data_directory()
    files = find_material_files(data_dir, args.materials)
    labels: List[str] = [extract_material_label(path) for path in files]

    for dataset_key in args.datasets:
        if dataset_key not in DATASET_VIEWS:
            raise ValueError(f"Unsupported dataset key: {dataset_key}")
        view = DATASET_VIEWS[dataset_key]

        series: List[Dict[str, np.ndarray]] = []
        print(f"\n=== Loading {dataset_key} ===")
        for file_path in files:
            print(f"  {file_path}")
            material_series = load_time_series(
                file_path=file_path,
                dataset=view.key,
                time_dataset=args.time_dataset,
                max_samples=args.max_samples,
            )
            series.append(material_series)

        min_len = min(item["time"].shape[0] for item in series) if series else 0
        savgol_opts = _prepare_savgol_opts(args, min_len) if min_len > 0 else None

        plot_overlay(series, labels, view=view, savgol_opts=savgol_opts)



if __name__ == "__main__":
    main()
