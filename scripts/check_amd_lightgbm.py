from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"lightgbm import failed: {exc}") from exc


def resolve_rocm_root() -> Path | None:
    direct = Path("/opt/rocm")
    if direct.exists():
        return direct

    candidates = sorted(Path("/opt").glob("rocm-*"))
    return candidates[-1] if candidates else None


def main() -> None:
    rocm_root = resolve_rocm_root()
    result: dict[str, object] = {
        "lightgbm_version": lgb.__version__,
        "lightgbm_path": str(Path(lgb.__file__).resolve()),
        "rocm_root": str(rocm_root) if rocm_root else None,
        "rocm_root_exists": rocm_root is not None,
    }

    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int32)
    model = lgb.LGBMClassifier(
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
        model.fit(X, y)
        result["gpu_probe_ok"] = True
        result["booster_params"] = model.booster_.params
    except Exception as exc:  # pragma: no cover
        result["gpu_probe_ok"] = False
        result["gpu_probe_error"] = f"{exc.__class__.__name__}: {exc}"

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
