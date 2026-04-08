from __future__ import annotations

import argparse
import json

from march_madness_ml.pipeline import run_bracket_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a men's March Madness model and optimize a pool bracket.")
    parser.add_argument("--season", type=int, default=2026, help="Tournament season to generate the bracket for.")
    parser.add_argument("--pool-size", type=int, default=15, help="Total bracket entries in your pool, including yours.")
    parser.add_argument("--simulations", type=int, default=5000, help="Monte Carlo simulations used for pool optimization.")
    parser.add_argument(
        "--model-backend",
        choices=("blend_l1_gpu", "logreg_l1", "lightgbm", "random_forest"),
        default="random_forest",
        help="Model family used for matchup training.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Execution target for LightGBM. 'gpu' uses the OpenCL GPU path when supported by the local build.",
    )
    parser.add_argument(
        "--no-clean-outputs",
        action="store_true",
        help="Keep existing generated files instead of clearing processed/models/reports first.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logging during the pipeline run.",
    )
    args = parser.parse_args()

    outputs = run_bracket_pipeline(
        season=args.season,
        pool_size=args.pool_size,
        simulations=args.simulations,
        model_backend=args.model_backend,
        device=args.device,
        clean_outputs=not args.no_clean_outputs,
        progress=not args.quiet,
    )
    print(json.dumps(outputs.__dict__, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
