import json
import time
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np


class WalkabilityDatasetWriter:
    """Append-only JSONL writer for per-scratch walkability data.

    Each record contains these as follows,
    - run_id, scene, episode, scratch_idx, leg, start_step, start_time
    - steps: [{t, mu, slip, accepted, fn, ft}] over the scratch window
    - result: dict as returned by WalkabilityAssessor.finalize()
    - meta: user-configurable extras (e.g., friction, commands)
    """

    def __init__(
        self,
        root_dir: str | Path,
        scene: str,
        run_id: str,
        *,
        noise_enabled: bool = False,
        noise_params: Dict[str, Dict[str, float]] | None = None,
        noise_seed: int | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.root_dir / "walkability_dataset.jsonl"
        self.scene = scene
        self.run_id = run_id
        # in-memory state for current scratch
        self._current = None
        self._scratch_counter = 0
        self.noise_enabled = noise_enabled
        self._rng = np.random.default_rng(noise_seed) if noise_enabled else None
        base_params: Dict[str, Dict[str, float]] = {
            "mu": {"rel": 0.05, "min": 5e3},
            "slip": {"rel": 0.10, "min": 1e-2},
            "fn": {"rel": 0.10, "min": 1.0},
            "ft": {"rel": 0.10, "min": 0.5},
            "base_lin_vel": {"rel": 0.10, "min": 1e-3},
            "base_ang_vel": {"rel": 0.10, "min": 1e-3},
            "base_qvel6": {"rel": 0.10, "min": 1e-3},
            "foot_vel": {"rel": 0.10, "min": 1e-3},
            "foot_grf": {"rel": 0.10, "min": 1.0},
        }
        if noise_params:
            for key, overrides in noise_params.items():
                if key in base_params and isinstance(overrides, dict):
                    base_params[key].update(
                        {k: float(v) for k, v in overrides.items() if k in {"rel", "min"}}
                    )
        self._noise_params = base_params

    def _noise_scale(self, key: str, value: float) -> float:
        params = self._noise_params.get(key, {})
        rel = float(params.get("rel", 0.0))
        minimum = float(params.get("min", 0.0))
        scale = abs(value) * rel
        return max(scale, minimum)

    def _add_noise_scalar(self, key: str, value: float | None) -> float | None:
        if not self.noise_enabled or value is None or self._rng is None:
            return value
        scale = self._noise_scale(key, value)
        if scale == 0.0:
            return float(value)
        return float(value + self._rng.normal(0.0, scale))

    def _add_noise_sequence(self, key: str, values: Iterable[float]) -> Sequence[float]:
        if not self.noise_enabled or self._rng is None:
            return [float(v) for v in values]
        params = self._noise_params.get(key, {})
        rel = float(params.get("rel", 0.0))
        minimum = float(params.get("min", 0.0))
        noisy = []
        for v in values:
            scale = max(abs(v) * rel, minimum)
            noisy.append(float(v + self._rng.normal(0.0, scale)))
        return noisy

    def begin_scratch(self, episode: int, start_step: int, leg: str):
        self._scratch_counter += 1
        self._current = {
            "run_id": self.run_id,
            "scene": self.scene,
            "episode": int(episode),
            "scratch_idx": int(self._scratch_counter),
            "leg": str(leg),
            "start_step": int(start_step),
            "start_time": float(time.time()),
            "steps": [],
        }

    def log_step(
        self,
        t: float,
        mu: float,
        slip: float,
        accepted: bool,
        fn: float | None = None,
        ft: float | None = None,
        base_lin_vel: list | tuple | None = None,
        base_ang_vel: list | tuple | None = None,
        base_qvel6: list | tuple | None = None,
        foot_vel: list | tuple | None = None,
        foot_grf: list | tuple | None = None,
    ):
        if self._current is None:
            return
        step = {
            "t": float(t),
            "mu": float(mu),
            "slip": float(slip),
            "accepted": bool(accepted),
            "fn": float(fn) if fn is not None else None,
            "ft": float(ft) if ft is not None else None,
        }
        if self.noise_enabled:
            step["mu"] = max(0.0, self._add_noise_scalar("mu", step["mu"]))
            slip_val = self._add_noise_scalar("slip", step["slip"])
            step["slip"] = max(0.0, slip_val if slip_val is not None else 0.0)
            step["fn"] = self._add_noise_scalar("fn", step["fn"])
            step["ft"] = self._add_noise_scalar("ft", step["ft"])
        if base_lin_vel is not None:
            values = self._add_noise_sequence("base_lin_vel", base_lin_vel)
            step["base_lin_vel"] = [float(x) for x in values]
        if base_ang_vel is not None:
            values = self._add_noise_sequence("base_ang_vel", base_ang_vel)
            step["base_ang_vel"] = [float(x) for x in values]
        if base_qvel6 is not None:
            values = self._add_noise_sequence("base_qvel6", base_qvel6)
            step["base_qvel6"] = [float(x) for x in values]
        if foot_vel is not None:
            values = self._add_noise_sequence("foot_vel", foot_vel)
            step["foot_vel"] = [float(x) for x in values]
        if foot_grf is not None:
            values = self._add_noise_sequence("foot_grf", foot_grf)
            step["foot_grf"] = [float(x) for x in values]
        self._current["steps"].append(step)

    def end_scratch(self, result: dict, meta: dict | None = None):
        if self._current is None:
            return
        record = dict(self._current)
        result_payload = dict(result)
        if "mu90" not in result_payload and "mu_robust" in result_payload:
            result_payload["mu90"] = result_payload.get("mu_robust")
        record["result"] = result_payload
        record["meta"] = meta or {}
        # Append as JSONL
        with self.file_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._current = None
