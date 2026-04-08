from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from time import perf_counter

import pandas as pd

from .bracket import (
    build_probability_lookup,
    build_seed_to_team_map,
    optimize_bracket_for_pool,
    prepare_slot_frame,
)
from .config import ProjectPaths
from .data import load_data_bundle, validate_raw_data
from .features import (
    build_current_season_field,
    build_historical_matchups,
    build_prediction_rows,
    build_team_season_features,
    feature_columns,
)
from .modeling import save_model, train_matchup_model


ROUND_LABELS = {
    0: "First Four",
    1: "Round of 64",
    2: "Round of 32",
    3: "Sweet 16",
    4: "Elite 8",
    5: "Final Four",
    6: "Championship",
}


@dataclass
class PipelineOutputs:
    validation: dict
    model_metrics: dict[str, float]
    model_backend: str
    model_device: str
    model_warnings: list[str]
    recommended_bracket: dict[str, int]
    candidate_name: str
    strategy: str
    readable_bracket_path: str
    candidate_summary_path: str
    team_features_path: str
    training_rows_path: str
    predictions_path: str
    model_path: str
    report_path: str
    cleaned_file_count: int


def _build_readable_bracket(
    best_bracket: dict[str, int],
    field: pd.DataFrame,
    slots: pd.DataFrame,
    region_names: dict[str, str],
) -> pd.DataFrame:
    def slot_round(slot: str) -> int:
        if not slot.startswith("R"):
            return 0
        return int(slot[1])

    def slot_region(slot: str) -> str:
        if slot.startswith("R") and len(slot) >= 3:
            return slot[2]
        if slot and slot[0] in {"W", "X", "Y", "Z"}:
            return slot[0]
        return ""

    def slot_game_label(slot: str, round_num: int) -> str:
        if round_num == 0:
            return "Play-In"
        if round_num <= 4:
            return f"{ROUND_LABELS[round_num]} Game {slot[-1]}"
        if slot == "R5WX":
            return "Final Four 1"
        if slot == "R5YZ":
            return "Final Four 2"
        if slot == "R6CH":
            return "National Championship"
        return slot

    # This turns the raw slot -> team id picks into something you can actually read without
    # cross-referencing ids by hand.
    team_lookup = field[["TeamID", "TeamName", "Seed", "SeedNum"]].drop_duplicates().set_index("TeamID")
    rows = []
    for row in slots.itertuples(index=False):
        team_id = int(best_bracket[row.Slot])
        team = team_lookup.loc[team_id]
        round_num = slot_round(row.Slot)
        region_code = slot_region(row.Slot)
        rows.append(
            {
                "Round": ROUND_LABELS.get(round_num, row.Slot),
                "Region": region_names.get(region_code, ""),
                "Game": slot_game_label(row.Slot, round_num),
                "Slot": row.Slot,
                "TeamName": team["TeamName"],
                "Seed": team["Seed"],
                "SeedNum": int(team["SeedNum"]),
                "TeamID": team_id,
                "_round_sort": round_num,
                "_region_sort": {"W": 0, "X": 1, "Y": 2, "Z": 3}.get(region_code, 4),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["_round_sort", "_region_sort", "Slot"])
        .drop(columns=["_round_sort", "_region_sort"])
        .reset_index(drop=True)
    )


def run_bracket_pipeline(
    season: int = 2026,
    pool_size: int = 15,
    simulations: int = 5000,
    root: str | None = None,
    model_backend: str = "random_forest",
    device: str = "auto",
    clean_outputs: bool = True,
    progress: bool = True,
) -> PipelineOutputs:
    started_at = perf_counter()

    def log(message: str) -> None:
        if progress:
            elapsed = perf_counter() - started_at
            print(f"[{elapsed:7.2f}s] {message}", flush=True)

    paths = ProjectPaths.from_root(root)
    paths.ensure_runtime_dirs()
    cleaned_files = _clean_generated_outputs(paths) if clean_outputs else 0
    if clean_outputs:
        log(f"cleared {cleaned_files} generated files")

    log("validating raw data")
    validation = validate_raw_data(paths)
    log("loading source tables")
    bundle = load_data_bundle(paths)
    log("building team features")
    team_features = build_team_season_features(bundle)
    log("building historical matchup training set")
    training_rows = build_historical_matchups(team_features, bundle.tourney_results)

    log(f"training {model_backend} model on {device}")
    artifacts = train_matchup_model(
        training_rows,
        backend=model_backend,
        device=device,
    )
    model_filename = (
        "mens_matchup_lightgbm.txt"
        if artifacts.backend == "lightgbm"
        else "mens_matchup_blend_l1_gpu.joblib"
        if artifacts.backend == "blend_l1_gpu"
        else f"mens_matchup_{artifacts.backend}.joblib"
    )
    model_path = paths.model_dir / model_filename
    save_model(artifacts.model, model_path)
    log(
        f"trained model backend={artifacts.backend} device={artifacts.device} "
        f"metrics={artifacts.metrics}"
    )

    log(f"building current field for season {season}")
    field = build_current_season_field(team_features, season=season)
    season_row = bundle.seasons.loc[bundle.seasons["Season"] == season]
    region_names = (
        {
            "W": str(season_row.iloc[0]["RegionW"]),
            "X": str(season_row.iloc[0]["RegionX"]),
            "Y": str(season_row.iloc[0]["RegionY"]),
            "Z": str(season_row.iloc[0]["RegionZ"]),
        }
        if not season_row.empty
        else {"W": "W", "X": "X", "Y": "Y", "Z": "Z"}
    )
    prediction_rows = build_prediction_rows(field)
    prediction_rows["WinProbability"] = artifacts.model.predict_proba(
        prediction_rows[feature_columns()]
    )[:, 1]
    log(f"generated {len(prediction_rows)} pairwise predictions")

    # The simulator asks for matchup odds over and over, so we precompute a fast lookup once.
    probability_lookup = build_probability_lookup(
        prediction_rows=prediction_rows,
        probabilities=prediction_rows["WinProbability"].to_numpy(),
    )
    slots = prepare_slot_frame(bundle.tourney_slots, season=season)
    seed_to_team = build_seed_to_team_map(bundle.tourney_seeds, season=season)
    seed_numbers = field.set_index("TeamID")["SeedNum"].astype(int).to_dict()
    log(
        f"optimizing bracket for pool_size={pool_size} with {simulations} simulations"
    )

    best_bracket, candidate_summary = optimize_bracket_for_pool(
        slots=slots,
        seed_to_team=seed_to_team,
        probability_lookup=probability_lookup,
        seed_numbers=seed_numbers,
        pool_size=pool_size,
        simulations=simulations,
        progress_callback=log if progress else None,
    )

    team_features_path = paths.processed_dir / f"team_features_{season}.csv"
    training_rows_path = paths.processed_dir / "historical_matchups.csv"
    predictions_path = paths.processed_dir / f"season_{season}_pairwise_predictions.csv"
    candidate_summary_path = paths.reports_dir / f"pool_{pool_size}_candidate_summary_{season}.csv"
    report_path = paths.reports_dir / f"recommended_bracket_{season}_pool_{pool_size}.json"
    readable_bracket_path = paths.reports_dir / f"recommended_bracket_{season}_pool_{pool_size}_readable.csv"
    readable_bracket = _build_readable_bracket(best_bracket.picks_by_slot, field, slots, region_names)

    team_features.to_csv(team_features_path, index=False)
    training_rows.to_csv(training_rows_path, index=False)
    prediction_rows.to_csv(predictions_path, index=False)
    candidate_summary.to_csv(candidate_summary_path, index=False)
    readable_bracket.to_csv(readable_bracket_path, index=False)
    # Keep one machine-friendly report around alongside the readable CSV outputs.
    report_path.write_text(
        json.dumps(
            {
                "season": season,
                "pool_size": pool_size,
                "model_metrics": artifacts.metrics,
                "model_backend": artifacts.backend,
                "model_device": artifacts.device,
                "model_warnings": artifacts.warnings,
                "candidate_name": best_bracket.name,
                "recommended_bracket": best_bracket.picks_by_slot,
                "strategy": best_bracket.strategy,
            },
            indent=2,
            sort_keys=True,
        )
    )
    log(f"wrote reports to {report_path}")

    return PipelineOutputs(
        validation=validation,
        model_metrics=artifacts.metrics,
        model_backend=artifacts.backend,
        model_device=artifacts.device,
        model_warnings=artifacts.warnings,
        recommended_bracket=best_bracket.picks_by_slot,
        candidate_name=best_bracket.name,
        strategy=best_bracket.strategy,
        readable_bracket_path=str(readable_bracket_path),
        candidate_summary_path=str(candidate_summary_path),
        team_features_path=str(team_features_path),
        training_rows_path=str(training_rows_path),
        predictions_path=str(predictions_path),
        model_path=str(model_path),
        report_path=str(report_path),
        cleaned_file_count=cleaned_files,
    )


def outputs_to_frame(outputs: PipelineOutputs) -> pd.DataFrame:
    return pd.DataFrame([asdict(outputs)])


def _clean_generated_outputs(paths: ProjectPaths) -> int:
    removed = 0
    for directory in (paths.processed_dir, paths.model_dir, paths.reports_dir):
        for child in directory.iterdir():
            if child.is_file():
                # We only clear generated files here, never directories.
                child.unlink()
                removed += 1
    return removed
