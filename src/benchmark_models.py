from __future__ import annotations

import time

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from march_madness_ml.data import load_data_bundle
from march_madness_ml.features import build_historical_matchups, build_team_season_features, feature_columns

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from march_madness_ml.modeling import BlendModel


def benchmark_model(name, model, X, y, groups) -> None:
    start = time.perf_counter()
    splitter = GroupKFold(n_splits=min(3, groups.nunique()))
    fold_probs = []
    fold_targets = []

    for fold_num, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups=groups), start=1):
        fold_start = time.perf_counter()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[valid_idx])[:, 1]
        fold_probs.extend(probs.tolist())
        fold_targets.extend(y.iloc[valid_idx].tolist())
        print(
            f"{name} fold {fold_num} took {time.perf_counter() - fold_start:.2f}s",
            flush=True,
        )

    total = time.perf_counter() - start
    print(
        f"{name} total={total:.2f}s "
        f"roc_auc={roc_auc_score(fold_targets, fold_probs):.4f} "
        f"log_loss={log_loss(fold_targets, fold_probs):.4f} "
        f"brier={brier_score_loss(fold_targets, fold_probs):.4f}",
        flush=True,
    )


def main() -> None:
    load_start = time.perf_counter()
    bundle = load_data_bundle()
    team_features = build_team_season_features(bundle)
    training_df = build_historical_matchups(team_features, bundle.tourney_results)
    X = training_df[feature_columns()]
    y = training_df["Target"].astype(int)
    groups = training_df["Season"]
    print(f"prepared training frame {training_df.shape} in {time.perf_counter() - load_start:.2f}s", flush=True)

    benchmark_model(
        "logreg_scaled",
        make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, solver="lbfgs", C=0.5),
        ),
        X,
        y,
        groups,
    )
    benchmark_model(
        "logreg_l1",
        make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=5000,
                solver="saga",
                penalty="l1",
                C=0.15,
            ),
        ),
        X,
        y,
        groups,
    )
    benchmark_model(
        "random_forest",
        RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            n_jobs=4,
            random_state=2026,
        ),
        X,
        y,
        groups,
    )
    benchmark_model(
        "hist_gb",
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=4,
            max_iter=250,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=2026,
        ),
        X,
        y,
        groups,
    )
    if lgb is not None:
        benchmark_model(
            "lightgbm_base",
            lgb.LGBMClassifier(
                objective="binary",
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                min_data_in_leaf=20,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                n_jobs=4,
                random_state=2026,
                device_type="cpu",
                verbosity=-1,
            ),
            X,
            y,
            groups,
        )
        benchmark_model(
            "lightgbm_tuned",
            lgb.LGBMClassifier(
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
                max_depth=-1,
                n_jobs=4,
                random_state=2026,
                device_type="cpu",
                verbosity=-1,
            ),
            X,
            y,
            groups,
        )
        benchmark_model(
            "blend_l1_lgbm",
            BlendModel(
                logreg_model=make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=5000,
                        solver="saga",
                        penalty="l1",
                        C=0.15,
                    ),
                ),
                lightgbm_model=lgb.LGBMClassifier(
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
                    random_state=2026,
                    device_type="cpu",
                    verbosity=-1,
                ),
                blend_weight=0.7,
            ),
            X,
            y,
            groups,
        )


if __name__ == "__main__":
    main()
