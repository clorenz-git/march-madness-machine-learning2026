from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ProjectPaths

REQUIRED_MENS_FILES = {
    "MTeams.csv": "Team lookup",
    "MRegularSeasonCompactResults.csv": "Historical regular season results",
    "MNCAATourneyCompactResults.csv": "Historical tournament results",
    "MNCAATourneySeeds.csv": "Historical and current seed assignments",
    "MNCAATourneySlots.csv": "Bracket structure for slot-by-slot simulation",
}

RECOMMENDED_MENS_FILES = {
    "MRegularSeasonDetailedResults.csv": "Possession-level box score features",
    "MNCAATourneyDetailedResults.csv": "Tournament box score features",
    "MMasseyOrdinals.csv": "External ranking signals",
    "MTeamConferences.csv": "Conference strength / auto-bid context",
    "MConferenceTourneyGames.csv": "Late-season momentum features",
}


@dataclass
class DataBundle:
    teams: pd.DataFrame
    seasons: pd.DataFrame
    regular_season_results: pd.DataFrame
    tourney_results: pd.DataFrame
    tourney_seeds: pd.DataFrame
    tourney_slots: pd.DataFrame
    regular_season_detailed_results: pd.DataFrame | None = None
    tourney_detailed_results: pd.DataFrame | None = None
    massey_ordinals: pd.DataFrame | None = None
    team_conferences: pd.DataFrame | None = None
    conference_tourney_games: pd.DataFrame | None = None


def _read_csv(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required raw file: {path}")
    return pd.read_csv(path)


def validate_raw_data(paths: ProjectPaths | None = None) -> dict[str, Any]:
    paths = paths or ProjectPaths.from_root()
    required_missing = [name for name in REQUIRED_MENS_FILES if not (paths.raw_dir / name).exists()]
    recommended_available = [name for name in RECOMMENDED_MENS_FILES if (paths.raw_dir / name).exists()]
    recommended_missing = [name for name in RECOMMENDED_MENS_FILES if not (paths.raw_dir / name).exists()]
    return {
        "raw_dir": str(paths.raw_dir),
        "required_missing": required_missing,
        "recommended_available": recommended_available,
        "recommended_missing": recommended_missing,
    }


def load_data_bundle(paths: ProjectPaths | None = None) -> DataBundle:
    paths = paths or ProjectPaths.from_root()
    status = validate_raw_data(paths)
    if status["required_missing"]:
        missing = ", ".join(status["required_missing"])
        raise FileNotFoundError(f"Missing required files in {paths.raw_dir}: {missing}")

    def optional(filename: str) -> pd.DataFrame | None:
        path = paths.raw_dir / filename
        # Optional files add feature depth, but the project still runs without them.
        return pd.read_csv(path) if path.exists() else None

    return DataBundle(
        teams=_read_csv(paths.raw_dir, "MTeams.csv"),
        seasons=_read_csv(paths.raw_dir, "MSeasons.csv"),
        regular_season_results=_read_csv(paths.raw_dir, "MRegularSeasonCompactResults.csv"),
        tourney_results=_read_csv(paths.raw_dir, "MNCAATourneyCompactResults.csv"),
        tourney_seeds=_read_csv(paths.raw_dir, "MNCAATourneySeeds.csv"),
        tourney_slots=_read_csv(paths.raw_dir, "MNCAATourneySlots.csv"),
        regular_season_detailed_results=optional("MRegularSeasonDetailedResults.csv"),
        tourney_detailed_results=optional("MNCAATourneyDetailedResults.csv"),
        massey_ordinals=optional("MMasseyOrdinals.csv"),
        team_conferences=optional("MTeamConferences.csv"),
        conference_tourney_games=optional("MConferenceTourneyGames.csv"),
    )


def extract_seed_number(seed: pd.Series) -> pd.Series:
    return (
        # Kaggle seed strings can look like "W01a", so we strip play-in suffixes first.
        seed.astype(str)
        .str.replace("a", "", regex=False)
        .str.replace("b", "", regex=False)
        .str.extract(r"(\d+)", expand=False)
        .astype(int)
    )
