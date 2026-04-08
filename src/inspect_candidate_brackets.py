from __future__ import annotations

import argparse

import pandas as pd

from march_madness_ml.bracket import (
    build_candidate_bracket,
    build_probability_lookup,
    build_seed_to_team_map,
    candidate_profiles_for_pool,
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


def readable_frame(entry_name: str, picks: dict[str, int], field: pd.DataFrame, slots: pd.DataFrame) -> pd.DataFrame:
    lookup = field[["TeamID", "TeamName", "Seed", "SeedNum"]].drop_duplicates().set_index("TeamID")
    rows = []
    for row in slots.itertuples(index=False):
        team_id = int(picks[row.Slot])
        team = lookup.loc[team_id]
        rows.append(
            {
                "candidate": entry_name,
                "slot": row.Slot,
                "team": team["TeamName"],
                "seed": team["Seed"],
                "seed_num": int(team["SeedNum"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect actual team picks for candidate bracket profiles.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--pool-size", type=int, default=15)
    args = parser.parse_args()

    bundle = load_data_bundle()
    team_features = build_team_season_features(bundle)
    historical_matchups = build_historical_matchups(team_features, bundle.tourney_results)
    artifacts = train_matchup_model(historical_matchups)
    field = build_current_season_field(team_features, args.season)
    prediction_rows = build_prediction_rows(field)
    prediction_rows["WinProbability"] = artifacts.model.predict_proba(
        prediction_rows[feature_columns()]
    )[:, 1]

    probability_lookup = build_probability_lookup(
        prediction_rows=prediction_rows,
        probabilities=prediction_rows["WinProbability"].to_numpy(),
    )
    slots = prepare_slot_frame(bundle.tourney_slots, season=args.season)
    seed_to_team = build_seed_to_team_map(bundle.tourney_seeds, season=args.season)
    seed_numbers = field.set_index("TeamID")["SeedNum"].astype(int).to_dict()

    frames = []
    for profile in candidate_profiles_for_pool(args.pool_size)[:4]:
        entry = build_candidate_bracket(
            slots=slots,
            seed_to_team=seed_to_team,
            probability_lookup=probability_lookup,
            seed_numbers=seed_numbers,
            profile=profile,
        )
        frames.append(readable_frame(profile.name, entry.picks_by_slot, field, slots))

    out = pd.concat(frames, ignore_index=True)
    focus_slots = [
        "X16",
        "Y11",
        "Y16",
        "Z11",
        "R2W4",
        "R2X4",
        "R2Y3",
        "R2Z4",
        "R3W2",
        "R3X2",
        "R3Y2",
        "R3Z2",
        "R4W1",
        "R4X1",
        "R4Y1",
        "R4Z1",
        "R5WX",
        "R5YZ",
        "R6CH",
    ]
    out = out[out["slot"].isin(focus_slots)].copy()
    out["slot"] = pd.Categorical(out["slot"], categories=focus_slots, ordered=True)
    out = out.sort_values(["slot", "candidate"])
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
