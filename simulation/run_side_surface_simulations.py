"""Batch runner for side-surface simulations.

This helper launches `simulation.run_simulation` concurrently for each of the
side surface scenes (grass, concrete, wood, sand, the slippery variants, etc.).

Example (run from the repo root):

    python -m simulation.run_side_surface_simulations --episodes 1 --seconds 45

The script forces headless execution (rendering disabled) and switches off
dataset logging and walkability plots so that multiple runs can execute in
parallel without GUI windows or filesystem contention.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable, Sequence


# Canonical mapping; order is shuffled per run using the provided seed.
SURFACE_SCENES: tuple[tuple[str, str], ...] = (
    ("grass", "side_grass"),
    ("concrete", "side_concrete"),
    ("wood", "side_wood"),
    ("sand", "side_sand"),
    ("slippery2", "side_slippery2"),
    ("slippery_damped", "side_slippery_damped"),
    ("slippery_damped2", "side_slippery_damped2"),
    ("slippery_damped3", "side_slippery_damped3"),
)


@dataclass(frozen=True)
class RunOptions:
    episodes: int
    seconds: float
    seed: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multiple side-surface simulations in parallel.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to run for each surface (default: 1).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=60.0,
        help="Maximum duration per episode in simulation seconds (default: 60).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum number of concurrent worker processes (default: CPU count or number of surfaces).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base RNG seed; each worker receives seed + index (default: random).",
    )
    parser.add_argument(
        "--surfaces",
        nargs="*",
        choices=[name for name, _ in SURFACE_SCENES],
        help="Subset of surfaces to simulate (defaults to all side surfaces).",
    )
    return parser.parse_args()


def _iter_surfaces(selected: Sequence[str] | None, rng: random.Random) -> Iterable[tuple[int, str, str]]:
    allowed = dict(SURFACE_SCENES)
    names = list(selected) if selected else [name for name, _ in SURFACE_SCENES]
    rng.shuffle(names)
    for idx, name in enumerate(names):
        if name not in allowed:
            raise ValueError(f"Unknown surface '{name}'. Available: {', '.join(allowed)}")
        yield idx, name, allowed[name]


def _load_config_for_scene(scene_name: str):
    """Reload the default config and tailor it to the requested scene."""

    cfg_module = importlib.reload(importlib.import_module("quadruped_pympc.config"))

    # Work on deep copies so the module-level defaults remain intact.
    cfg_module.simulation_params = copy.deepcopy(cfg_module.simulation_params)
    cfg_module.mpc_params = copy.deepcopy(cfg_module.mpc_params)

    sim_cfg = cfg_module.simulation_params
    sim_cfg["scene"] = scene_name

    # Disable interactive / GUI-heavy features for batch execution.
    sim_cfg["mode"] = "forward"
    sim_cfg["walkability_live_plot"] = False
    sim_cfg["walkability_show_final"] = False
    sim_cfg["walkability_save_final"] = False
    sim_cfg["walkability_dataset_enabled"] = True
    sim_cfg["walkability_use_ml_lstm"] = False
    sim_cfg["walkability_use_ml_mlp"] = True
    sim_cfg["scripted_navigation_enabled"] = False

    return cfg_module


def _run_single_surface(
    index: int,
    label: str,
    scene_name: str,
    options: RunOptions,
) -> tuple[str, bool, str | None]:
    """Worker entry point executed in a separate process."""

    try:
        cfg_module = _load_config_for_scene(scene_name)

        # Ensure sibling modules (e.g. CameraDataCollector) are importable when
        # simulation.py uses absolute imports.
        import sys
        from pathlib import Path

        pkg_dir = Path(__file__).resolve().parent
        if str(pkg_dir) not in sys.path:
            sys.path.insert(0, str(pkg_dir))

        # Late import so it happens inside the worker process.
        if __package__:
            from . import simulation as simulation_module  # type: ignore[import]
        else:  # pragma: no cover - direct execution fallback
            import sys
            from pathlib import Path

            repo_root = Path(__file__).resolve().parents[1]
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            import simulation.simulation as simulation_module  # type: ignore[import]

        simulation_module.run_simulation(
            qpympc_cfg=cfg_module,
            process=index,
            num_episodes=options.episodes,
            num_seconds_per_episode=options.seconds,
            render=False,
            seed=options.seed + index,
        )

        return label, True, None
    except Exception as exc:  # pragma: no cover - best effort error propagation
        return label, False, str(exc)


def main() -> None:
    args = _parse_args()

    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        # Already set by the parent process.
        pass

    surface_seed = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
    surface_iter = list(_iter_surfaces(args.surfaces, rng=random.Random(surface_seed)))
    if not surface_iter:
        raise SystemExit("No surfaces selected to simulate.")

    max_workers = args.max_workers or min(mp.cpu_count(), len(surface_iter))
    options = RunOptions(
        episodes=args.episodes,
        seconds=args.seconds,
        seed=int(surface_seed),
    )

    summary: list[tuple[str, bool, str | None]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_run_single_surface, idx, label, scene, options): label
            for idx, label, scene in surface_iter
        }
        for future in as_completed(futures):
            label = futures[future]
            result_label, ok, err = future.result()
            status = "completed" if ok else "failed"
            print(f"[{status.upper():>9}] {result_label}")
            if err:
                print(f"    ↳ {err}")
            summary.append((label, ok, err))

    failures = [label for label, ok, _ in summary if not ok]
    if failures:
        failed_str = ", ".join(failures)
        raise SystemExit(f"Simulation runs failed for: {failed_str}")


if __name__ == "__main__":
    main()
