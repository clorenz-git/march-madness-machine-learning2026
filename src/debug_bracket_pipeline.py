from __future__ import annotations

import argparse
import time

from march_madness_ml.bracket import (
    build_probability_lookup,
    build_seed_to_team_map,
    optimize_bracket_for_pool,
    prepare_slot_frame,
)
from march_madness_ml.data import load_data_bundle
from march_madness_ml.features import (
    build_current_season_field,
    build_historical_matchups,
    build_prediction_rows,
    build_team_season_features,
    feature_columns,
)
from march_madness_ml.modeling import train_matchup_model


def checkpoint(label: str, start_time: float) -> None:
    elapsed = time.perf_counter() - start_time
    print(f"[{elapsed:8.2f}s] {label}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug the bracket pipeline with visible checkpoints.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--pool-size", type=int, default=15)
    parser.add_argument("--simulations", type=int, default=100)
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = load_data_bundle()
    checkpoint(
        "loaded raw bundle "
        f"regular={bundle.regular_season_results.shape} "
        f"detailed={None if bundle.regular_season_detailed_results is None else bundle.regular_season_detailed_results.shape} "
        f"massey={None if bundle.massey_ordinals is None else bundle.massey_ordinals.shape}",
        t0,
    )

    team_features = build_team_season_features(bundle)
    checkpoint(f"built team features {team_features.shape}", t0)

    historical_matchups = build_historical_matchups(team_features, bundle.tourney_results)
    checkpoint(f"built historical matchups {historical_matchups.shape}", t0)

    artifacts = train_matchup_model(historical_matchups)
    checkpoint(f"trained model metrics={artifacts.metrics}", t0)

    field = build_current_season_field(team_features, args.season)
    prediction_rows = build_prediction_rows(field)
    prediction_rows["WinProbability"] = artifacts.model.predict_proba(
        prediction_rows[feature_columns()]
    )[:, 1]
    checkpoint(
        f"built season field={field.shape} pairwise_rows={prediction_rows.shape}",
        t0,
    )

    probability_lookup = build_probability_lookup(
        prediction_rows=prediction_rows,
        probabilities=prediction_rows["WinProbability"].to_numpy(),
    )
    slots = prepare_slot_frame(bundle.tourney_slots, season=args.season)
    seed_to_team = build_seed_to_team_map(bundle.tourney_seeds, season=args.season)
    seed_numbers = field.set_index("TeamID")["SeedNum"].astype(int).to_dict()
    checkpoint(
        f"prepared bracket slots={slots.shape} seed_teams={len(seed_to_team)}",
        t0,
    )

    best_bracket, candidate_summary = optimize_bracket_for_pool(
        slots=slots,
        seed_to_team=seed_to_team,
        probability_lookup=probability_lookup,
        seed_numbers=seed_numbers,
        pool_size=args.pool_size,
        simulations=args.simulations,
    )
    checkpoint(
        f"optimized bracket strategy={best_bracket.strategy} summary_rows={candidate_summary.shape}",
        t0,
    )
    print(candidate_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
