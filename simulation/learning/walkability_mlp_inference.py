from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

try:
    from torch.serialization import add_safe_globals

    add_safe_globals([StandardScaler, np.core.multiarray.scalar])
except (ImportError, AttributeError):
    pass

from .ml_LSTM_walkability import _extract_step_features, pad_or_trim
from .ml_MLP_walkability import DEFAULT_MLP_CHECKPOINT, WalkabilityMLP
from .walkability_inference import WalkabilityPrediction


class WalkabilityMLPPredictor:
    """Load the trained MLP checkpoint and expose flattened inference."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path or DEFAULT_MLP_CHECKPOINT)
        self.device = torch.device(device)
        self.model: WalkabilityMLP | None = None
        self.scaler: StandardScaler | None = None
        self.window_size: int | None = None
        self.feature_dim: int | None = None
        self.input_size: int | None = None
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
                f"Walkability MLP checkpoint not found at {self.checkpoint_path}. "
                "Run ml_MLP_walkability.py to generate it."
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
        self.input_size = int(checkpoint["input_size"])
        self.scaler = checkpoint.get("scaler")
        if self.scaler is None:
            raise ValueError("Checkpoint missing fitted scaler; retrain with ml_MLP_walkability.py.")

        self.model = WalkabilityMLP(input_size=self.input_size)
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

    def _prepare_features(self, steps: Sequence[dict] | np.ndarray) -> np.ndarray:
        if isinstance(steps, np.ndarray):
            seq = steps.astype(np.float32)
        else:
            seq = np.asarray([_extract_step_features(step) for step in steps], dtype=np.float32)

        if seq.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {seq.shape[-1]}")
        if self.window_size is None or self.scaler is None:
            raise RuntimeError("Predictor not initialized correctly.")

        normalized = pad_or_trim(seq, self.window_size)
        flat = normalized.reshape(-1, self.feature_dim)
        transformed = self.scaler.transform(flat).reshape(1, -1)
        return transformed.astype(np.float32)

    def predict(self, steps: Sequence[dict] | np.ndarray) -> WalkabilityPrediction:
        if self.model is None:
            raise RuntimeError("Predictor not loaded.")

        features = self._prepare_features(steps)
        tensor = torch.tensor(features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return WalkabilityPrediction(
            walkable_prob=float(probs[1]),
            not_walkable_prob=float(probs[0]),
            logits=logits.cpu().numpy()[0],
        )
