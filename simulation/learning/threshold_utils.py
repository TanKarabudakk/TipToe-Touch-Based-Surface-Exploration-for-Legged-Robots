from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def compute_walkable_thresholds(
    dataset_path: Path,
    mu_percentile: float = 0.90,
    slip_percentile: float = 0.90,
) -> Tuple[float | None, float | None, Dict[str, float | None]]:
    """Estimate thresholds using scratch-level summaries from both outcomes.

    Returns a tuple ``(mu_threshold, slip_threshold, details)`` where ``details``
    includes per-class percentiles to aid downstream logging.
    """

    mu_walkable: list[float] = []
    mu_not_walkable: list[float] = []
    slip_walkable: list[float] = []
    slip_not_walkable: list[float] = []

    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            result = record.get("result", {})
            if not isinstance(result, dict):
                continue

            walkable = bool(result.get("walkable", False))

            mu_val = result.get("mu90") if "mu90" in result else result.get("mu_robust")
            slip_val = result.get("mean_slip_speed")

            try:
                if mu_val is not None:
                    (mu_walkable if walkable else mu_not_walkable).append(float(mu_val))
            except (TypeError, ValueError):
                pass

            try:
                if slip_val is not None:
                    (slip_walkable if walkable else slip_not_walkable).append(float(slip_val))
            except (TypeError, ValueError):
                pass

    def _quantile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        try:
            return float(np.quantile(values, q))
        except Exception:
            return None

    mu_walk_q = _quantile(mu_walkable, mu_percentile)
    mu_not_walk_q = _quantile(mu_not_walkable, mu_percentile)
    slip_walk_q = _quantile(slip_walkable, slip_percentile)
    slip_not_walk_q = _quantile(slip_not_walkable, slip_percentile)

    def _blend(a: float | None, b: float | None) -> float | None:
        if a is None and b is None:
            return None
        if a is None:
            return b
        if b is None:
            return a
        return (a + b) / 2.0

    mu_thr = _blend(mu_walk_q, mu_not_walk_q)
    slip_thr = _blend(slip_walk_q, slip_not_walk_q)

    details: Dict[str, float | None] = {
        "mu_walkable": mu_walk_q,
        "mu_not_walkable": mu_not_walk_q,
        "slip_walkable": slip_walk_q,
        "slip_not_walkable": slip_not_walk_q,
    }

    return mu_thr, slip_thr, details
