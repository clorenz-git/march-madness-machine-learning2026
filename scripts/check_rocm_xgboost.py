from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"xgboost import failed: {exc}") from exc


def resolve_rocm_root() -> Path | None:
    direct = Path("/opt/rocm")
    if direct.exists():
        return direct

    candidates = sorted(Path("/opt").glob("rocm-*"))
    return candidates[-1] if candidates else None


def main() -> None:
    rocm_root = resolve_rocm_root()
    result: dict[str, object] = {
        "xgboost_version": xgb.__version__,
        "build_info": xgb.build_info(),
        "rocm_root": str(rocm_root) if rocm_root else None,
        "rocm_root_exists": rocm_root is not None,
    }

    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int32)
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=2,
        max_depth=2,
        learning_rate=0.3,
        eval_metric="logloss",
        tree_method="hist",
        device="cuda",
        n_jobs=1,
        random_state=2026,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            model.fit(X, y)
            warning_messages = [str(item.message) for item in caught_warnings]
            result["gpu_probe_warnings"] = warning_messages
            result["gpu_probe_ok"] = not any(
                "No visible GPU is found" in message or "not compiled with CUDA support" in message
                for message in warning_messages
            )
        except Exception as exc:  # pragma: no cover
            result["gpu_probe_ok"] = False
            result["gpu_probe_error"] = f"{exc.__class__.__name__}: {exc}"
            result["gpu_probe_warnings"] = [str(item.message) for item in caught_warnings]

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
