from __future__ import annotations

from functools import lru_cache
import warnings as pywarnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_columns

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional dependency at runtime
    lgb = None


@dataclass
class ModelArtifacts:
    model: Any
    metrics: dict[str, float]
    feature_names: list[str]
    backend: str
    device: str
    warnings: list[str]


class BlendModel:
    def __init__(self, logreg_model: Any, lightgbm_model: Any, blend_weight: float = 0.7) -> None:
        self.logreg_model = logreg_model
        self.lightgbm_model = lightgbm_model
        self.blend_weight = blend_weight

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BlendModel":
        self.logreg_model.fit(X, y)
        self.lightgbm_model.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        logreg_probs = self.logreg_model.predict_proba(X)
        lightgbm_probs = self.lightgbm_model.predict_proba(X)
        # We blend on the positive class and rebuild the full probability matrix from that.
        positive = (
            self.blend_weight * logreg_probs[:, 1]
            + (1.0 - self.blend_weight) * lightgbm_probs[:, 1]
        )
        negative = 1.0 - positive
        return np.column_stack([negative, positive])


def _resolve_backend(backend: str) -> str:
    normalized = backend.strip().lower()
    if normalized not in {"random_forest", "lightgbm", "logreg_l1", "blend_l1_gpu"}:
        raise ValueError(f"Unsupported model backend: {backend}")
    if normalized in {"lightgbm", "blend_l1_gpu"} and lgb is None:
        raise ImportError("lightgbm is not installed. Install it or use backend='random_forest'.")
    return normalized


def _resolve_requested_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized not in {"auto", "cpu", "gpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}")
    if normalized == "auto":
        return "gpu" if _lightgbm_gpu_runtime_available() else "cpu"
    if normalized in {"gpu", "cuda"}:
        return "gpu"
    return "cpu"


def _lightgbm_gpu_warning_message(caught_warnings: list[pywarnings.WarningMessage]) -> str | None:
    for warning in caught_warnings:
        message = str(warning.message)
        lower = message.lower()
        if "opencl" in lower or "gpu" in lower:
            return message
    return None


@lru_cache(maxsize=1)
def _lightgbm_gpu_runtime_available() -> bool:
    if lgb is None:
        return False

    # LightGBM can be installed without a working GPU runtime, so we probe it once up front.
    probe_X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    probe_y = np.array([0, 0, 1, 1], dtype=np.int32)
    probe_model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=8,
        learning_rate=0.2,
        num_leaves=15,
        min_data_in_leaf=1,
        n_jobs=1,
        device_type="gpu",
        verbosity=-1,
    )
    try:
        with pywarnings.catch_warnings(record=True) as caught_warnings:
            pywarnings.simplefilter("always")
            probe_model.fit(probe_X, probe_y)
        return _lightgbm_gpu_warning_message(caught_warnings) is None
    except Exception:
        return False


def _build_random_forest_model(random_state: int = 2026) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        n_jobs=4,
        random_state=random_state,
    )


def _build_logreg_l1_model(random_state: int = 2026) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=5000,
            solver="saga",
            penalty="l1",
            C=0.15,
            random_state=random_state,
        ),
    )


def _build_lightgbm_model(device: str, random_state: int = 2026) -> Any:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=900,
        learning_rate=0.02,
        num_leaves=31,
        min_data_in_leaf=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_lambda=3.0,
        reg_alpha=0.5,
        n_jobs=4,
        random_state=random_state,
        device_type=device,
        verbosity=-1,
    )


def _build_blend_model(device: str, random_state: int = 2026) -> Any:
    return BlendModel(
        logreg_model=_build_logreg_l1_model(random_state=random_state),
        lightgbm_model=_build_lightgbm_model(device=device, random_state=random_state),
        blend_weight=0.7,
    )


def build_model(
    backend: str = "random_forest",
    device: str = "auto",
    random_state: int = 2026,
) -> tuple[Any, str]:
    resolved_backend = _resolve_backend(backend)
    if resolved_backend == "random_forest":
        return _build_random_forest_model(random_state=random_state), "cpu"
    if resolved_backend == "logreg_l1":
        return _build_logreg_l1_model(random_state=random_state), "cpu"
    if resolved_backend == "blend_l1_gpu":
        resolved_device = _resolve_requested_device(device)
        return _build_blend_model(device=resolved_device, random_state=random_state), resolved_device

    resolved_device = _resolve_requested_device(device)
    return _build_lightgbm_model(device=resolved_device, random_state=random_state), resolved_device


def train_matchup_model(
    training_df: pd.DataFrame,
    random_state: int = 2026,
    backend: str = "random_forest",
    device: str = "auto",
) -> ModelArtifacts:
    features = feature_columns()
    X = training_df[features]
    y = training_df["Target"].astype(int)
    groups = training_df["Season"]
    resolved_backend = _resolve_backend(backend)
    warnings: list[str] = []
    effective_device = device

    # GroupKFold keeps seasons together so we do not leak tournament information across years.
    splitter = GroupKFold(n_splits=min(3, groups.nunique()))
    oof = pd.Series(index=training_df.index, dtype=float)
    for train_idx, valid_idx in splitter.split(X, y, groups=groups):
        model, resolved_device = build_model(
            backend=resolved_backend,
            device=effective_device,
            random_state=random_state,
        )
        try:
            with pywarnings.catch_warnings(record=True) as caught_warnings:
                pywarnings.simplefilter("always")
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
            gpu_warning = _lightgbm_gpu_warning_message(caught_warnings)
            if resolved_backend in {"lightgbm", "blend_l1_gpu"} and resolved_device == "gpu" and gpu_warning:
                raise RuntimeError(gpu_warning)
        except Exception as exc:
            if resolved_backend in {"lightgbm", "blend_l1_gpu"} and resolved_device == "gpu":
                # If GPU training flakes out, we fall back instead of failing the whole pipeline.
                warnings.append(
                    "GPU-assisted model execution was unavailable, so training fell back to CPU: "
                    f"{exc.__class__.__name__}: {exc}"
                )
                effective_device = "cpu"
                model, resolved_device = build_model(
                    backend=resolved_backend,
                    device=effective_device,
                    random_state=random_state,
                )
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
            else:
                raise
        oof.iloc[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]

    # These metrics come from out-of-fold predictions, so they are a better reality check than
    # scoring on the final fitted model.
    metrics = {
        "roc_auc": float(roc_auc_score(y, oof)),
        "log_loss": float(log_loss(y, oof)),
        "brier_score": float(brier_score_loss(y, oof)),
    }

    final_model, resolved_device = build_model(
        backend=resolved_backend,
        device=effective_device,
        random_state=random_state,
    )
    try:
        with pywarnings.catch_warnings(record=True) as caught_warnings:
            pywarnings.simplefilter("always")
            final_model.fit(X, y)
        gpu_warning = _lightgbm_gpu_warning_message(caught_warnings)
        if resolved_backend in {"lightgbm", "blend_l1_gpu"} and resolved_device == "gpu" and gpu_warning:
            raise RuntimeError(gpu_warning)
    except Exception as exc:
        if resolved_backend in {"lightgbm", "blend_l1_gpu"} and resolved_device == "gpu":
            warnings.append(
                "GPU-assisted model execution was unavailable fell back to CPU: "
                f"{exc.__class__.__name__}: {exc}"
            )
            final_model, resolved_device = build_model(
                backend=resolved_backend,
                device="cpu",
                random_state=random_state,
            )
            final_model.fit(X, y)
        else:
            raise

    return ModelArtifacts(
        model=final_model,
        metrics=metrics,
        feature_names=features,
        backend=resolved_backend,
        device=resolved_device,
        warnings=warnings,
    )


def save_model(model: Any, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "booster_") and output_path.suffix == ".txt":
        # LightGBM boosters can be saved directly in their native text format.
        model.booster_.save_model(str(output_path))
        return
    joblib.dump(model, output_path)
