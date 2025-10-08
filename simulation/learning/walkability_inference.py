from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# from .ml_test_walkability import (
from .ml_LSTM_walkability import (
    DEFAULT_CHECKPOINT,
    WalkabilityLSTM,
    _extract_step_features,
    pad_or_trim,
)

try:
    from torch.serialization import add_safe_globals

    add_safe_globals([StandardScaler, np.core.multiarray.scalar])
except (ImportError, AttributeError):
    pass


@dataclass
class WalkabilityPrediction:
    walkable_prob: float
    not_walkable_prob: float
    logits: np.ndarray


class WalkabilitySequencePredictor:
    """Load the trained LSTM + scaler and offer sequence-level inference."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or DEFAULT_CHECKPOINT)
        self.device = torch.device(device)
        self.model: WalkabilityLSTM | None = None
        self.scaler = None
        self.window_size: int | None = None
        self.feature_dim: int | None = None
        self.recommended_mu_min: float | None = None
        self.recommended_slip_speed_max: float | None = None
        self.recommended_not_walkable_mu_max: float | None = None
        self.recommended_not_walkable_slip_speed_min: float | None = None
        self.walkable_thresholds: dict[str, Any] | None = None
        self.not_walkable_thresholds: dict[str, Any] | None = None
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Walkability checkpoint not found at {self.checkpoint_path}. "
                # "Run ml_test_walkability.py to generate it."
                "Run ml_LSTM_walkability.py to generate it."
            )

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.window_size = int(checkpoint["window_size"])
        self.feature_dim = int(checkpoint["feature_dim"])
        self.scaler = checkpoint.get("scaler")
        if self.scaler is None:
            raise ValueError("Checkpoint missing fitted scaler; retrain with latest script.")

        self.model = WalkabilityLSTM(input_size=self.feature_dim)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

        self.recommended_mu_min = checkpoint.get("recommended_mu_min")
        self.recommended_slip_speed_max = checkpoint.get("recommended_slip_speed_max")
        self.recommended_not_walkable_mu_max = checkpoint.get(
            "recommended_not_walkable_mu_max"
        )
        self.recommended_not_walkable_slip_speed_min = checkpoint.get(
            "recommended_not_walkable_slip_speed_min"
        )
        self.walkable_thresholds = checkpoint.get("walkable_thresholds")
        self.not_walkable_thresholds = checkpoint.get("not_walkable_thresholds")

    def _normalize_steps(self, steps: Sequence[dict] | np.ndarray) -> np.ndarray:
        if isinstance(steps, np.ndarray):
            raw = steps.astype(np.float32)
        else:
            rows = [_extract_step_features(step) for step in steps]
            raw = np.asarray(rows, dtype=np.float32)

        if raw.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features, got {raw.shape[-1]}"
            )

        raw = pad_or_trim(raw, self.window_size)
        scaled = self.scaler.transform(raw.reshape(-1, self.feature_dim))
        return scaled.reshape(raw.shape)

    def predict(self, steps: Sequence[dict] | np.ndarray) -> WalkabilityPrediction:
        if self.model is None:
            raise RuntimeError("Predictor not loaded.")

        features = self._normalize_steps(steps)
        tensor = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return WalkabilityPrediction(
            walkable_prob=float(probs[1]),
            not_walkable_prob=float(probs[0]),
            logits=logits.cpu().numpy()[0],
        )


def load_default_predictor(device: str = "cpu") -> WalkabilitySequencePredictor:
    """Helper to load the default checkpoint if it exists."""

    predictor = WalkabilitySequencePredictor(device=device)
    return predictor
