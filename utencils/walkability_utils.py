# This function is used  to get avg slip and friction statistics from walkability samples for better setting tresholds
# Is a helper function

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "walkability"
    / "walkability_dataset.jsonl"
)


def summarize_mu_slip(
    records: Iterable[Mapping[str, Any]],
    mu_percentile: float = 0.90,
    include_rejected: bool = False,
    slip_percentile: float = 0.90,
) -> dict[str, Any]:
    """Gather aggregate slip and friction statistics from walkability samples.

    Returns a dictionary with an ``overall`` entry plus separate summaries for
    steps originating from walkable vs. non-walkable scratches (when that
    information is available in the record's ``result`` field).
    """

    buckets: dict[str, dict[str, list[float]]] = {
        "overall": {"mu": [], "slip": []},
        "walkable": {"mu": [], "slip": []},
        "not_walkable": {"mu": [], "slip": []},
    }

    def _append(bucket_key: str, mu: float, slip: float) -> None:
        buckets[bucket_key]["mu"].append(mu)
        buckets[bucket_key]["slip"].append(slip)

    def _accumulate(step: Mapping[str, Any], decision: bool | None) -> None:
        accepted = bool(step.get("accepted", True))
        if not include_rejected and not accepted:
            return

        mu = step.get("mu")
        slip = step.get("slip")
        if mu is None or slip is None:
            return
        try:
            mu_f = float(mu)
            slip_f = float(slip)
        except (TypeError, ValueError):
            return

        _append("overall", mu_f, slip_f)
        if decision is True:
            _append("walkable", mu_f, slip_f)
        elif decision is False:
            _append("not_walkable", mu_f, slip_f)

    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("Each record must be a mapping/dict-like object")

        result = record.get("result")
        decision: bool | None = None
        if isinstance(result, Mapping) and "walkable" in result:
            try:
                decision = bool(result.get("walkable"))
            except Exception:
                decision = None

        raw_steps = record.get("steps")
        used_step_data = False
        if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, (str, bytes)):
            for step in raw_steps:
                if isinstance(step, Mapping):
                    _accumulate(step, decision)
                    used_step_data = True

        if not used_step_data:
            if isinstance(result, Mapping):
                mu_fallback = result.get("mu_robust")
                slip_fallback = result.get("mean_slip_speed")
            else:
                mu_fallback = record.get("mu")
                slip_fallback = record.get("slip")

            if mu_fallback is not None and slip_fallback is not None:
                try:
                    mu_f = float(mu_fallback)
                    slip_f = float(slip_fallback)
                except (TypeError, ValueError):
                    pass
                else:
                    _append("overall", mu_f, slip_f)
                    if decision is True:
                        _append("walkable", mu_f, slip_f)
                    elif decision is False:
                        _append("not_walkable", mu_f, slip_f)

    def _build_summary(mu_list: list[float], slip_list: list[float]) -> dict[str, Any]:
        if not mu_list or not slip_list:
            return {
                "count": 0,
                "mean_slip": None,
                "mu_percentile": None,
                "slip_percentile": None,
                "mu_mean": None,
            }

        mu_array = np.asarray(mu_list, dtype=float)
        slip_array = np.asarray(slip_list, dtype=float)

        try:
            mu_q = float(np.quantile(mu_array, mu_percentile))
        except Exception:
            mu_q = None

        try:
            slip_q = float(np.quantile(slip_array, slip_percentile))
        except Exception:
            slip_q = None

        return {
            "count": int(len(mu_array)),
            "mean_slip": float(np.mean(slip_array)),
            "mu_mean": float(np.mean(mu_array)),
            "mu_percentile": mu_q,
            "slip_percentile": slip_q,
        }

    return {
        "overall": _build_summary(buckets["overall"]["mu"], buckets["overall"]["slip"]),
        "by_decision": {
            "walkable": _build_summary(buckets["walkable"]["mu"], buckets["walkable"]["slip"]),
            "not_walkable": _build_summary(buckets["not_walkable"]["mu"], buckets["not_walkable"]["slip"]),
        },
    }


def print_mu_slip_summary(summary: Mapping[str, Any]) -> None:
    """Pretty-print the summary produced by :func:`summarize_mu_slip`."""

    overall = summary.get("overall", {})
    count = overall.get("count", 0)
    if not count:
        print("No walkability samples available.")
        return

    def _print_block(title: str, block: Mapping[str, Any]) -> None:
        blk_count = block.get("count", 0)
        print(f"{title}:")
        print(f"  samples         : {blk_count}")
        mean_slip = block.get("mean_slip")
        mu_mean = block.get("mu_mean")
        mu_percentile = block.get("mu_percentile")
        slip_percentile_val = block.get("slip_percentile")
        if mean_slip is not None:
            print(f"  mean slip [m/s] : {mean_slip:.4f}")
        if mu_mean is not None:
            print(f"  mean mu         : {mu_mean:.4f}")
        if mu_percentile is not None:
            print(f"  mu_percentile   : {mu_percentile:.4f}")
        if slip_percentile_val is not None:
            print(f"  slip_percentile : {slip_percentile_val:.4f}")

    print("Walkability summary (all samples):")
    _print_block("  overall", overall)

    by_decision = summary.get("by_decision", {})
    walkable_block = by_decision.get("walkable", {})
    not_walkable_block = by_decision.get("not_walkable", {})

    if walkable_block.get("count", 0) or not_walkable_block.get("count", 0):
        print("Walkability summary by decision:")
        if walkable_block.get("count", 0):
            _print_block("  walkable", walkable_block)
        if not_walkable_block.get("count", 0):
            _print_block("  not walkable", not_walkable_block)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def recommend_thresholds(
    dataset_path: Path,
    mu_percentile: float = 0.90,
    slip_percentile: float = 0.90,
    include_rejected: bool = False,
) -> dict[str, Any]:
    """Derive threshold suggestions from a walkability dataset."""

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    records = _load_jsonl(dataset_path)
    summary = summarize_mu_slip(
        records,
        mu_percentile=mu_percentile,
        slip_percentile=slip_percentile,
        include_rejected=include_rejected,
    )

    walkable_stats = summary.get("by_decision", {}).get("walkable", {})
    mu_recommended = walkable_stats.get("mu_percentile")
    slip_recommended = walkable_stats.get("slip_percentile")

    overall = summary.get("overall", {})
    if mu_recommended is None:
        mu_recommended = overall.get("mu_percentile")
    if slip_recommended is None:
        slip_recommended = overall.get("slip_percentile")

    thresholds = {
        "recommended_mu_min": float(mu_recommended) if mu_recommended is not None else None,
        "recommended_slip_speed_max": float(slip_recommended) if slip_recommended is not None else None,
        "summary": summary,
    }
    return thresholds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize walkability datasets.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_DATASET],
        help="JSONL files to aggregate (default: project walkability dataset).",
    )
    parser.add_argument(
        "--mu-percentile",
        type=float,
        default=0.90,
        help="Quantile of mu to report (default: 0.90).",
    )
    parser.add_argument(
        "--slip-percentile",
        type=float,
        default=0.90,
        help="Quantile of slip speed to report (default: 0.90).",
    )
    parser.add_argument(
        "--include-rejected",
        action="store_true",
        help="Include samples marked accepted=False in the statistics.",
    )
    args = parser.parse_args(argv)

    records: list[dict[str, Any]] = []
    for path in args.paths:
        if not path.exists():
            print(f"Warning: {path} does not exist; skipping.")
            continue
        try:
            records.extend(_load_jsonl(path))
        except Exception as exc:
            print(f"Warning: failed to load {path}: {exc}")

    summary = summarize_mu_slip(
        records,
        mu_percentile=args.mu_percentile,
        include_rejected=args.include_rejected,
        slip_percentile=args.slip_percentile,
    )
    print_mu_slip_summary(summary)

    walkable_block = summary.get("by_decision", {}).get("walkable", {})
    mu_thr = walkable_block.get("mu_percentile")
    slip_thr = walkable_block.get("slip_percentile")
    if mu_thr is not None or slip_thr is not None:
        mu_str = f"{mu_thr:.3f}" if mu_thr is not None else "n/a"
        slip_str = f"{slip_thr:.3f}" if slip_thr is not None else "n/a"
        print(f"Suggested thresholds → mu_min={mu_str}, slip_speed_max={slip_str}")


if __name__ == "__main__":
    main()
