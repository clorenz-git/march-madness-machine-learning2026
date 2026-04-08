from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .config import DEFAULT_SCORING_BY_ROUND


@dataclass
class BracketEntry:
    picks_by_slot: dict[str, int]
    name: str
    strategy: str


@dataclass
class CandidateProfile:
    name: str
    favor_multiplier: float
    leverage_multiplier: float
    upset_bonus: float
    max_seed_gap: int
    championship_boost: float = 0.0


def _lookup_team(
    reference: str,
    resolved_slots: dict[str, int],
    seed_to_team: dict[str, int],
) -> int:
    if reference in resolved_slots:
        return resolved_slots[reference]
    if reference in seed_to_team:
        return seed_to_team[reference]
    raise KeyError(f"Could not resolve slot reference '{reference}'.")


def _round_from_slot(slot: str) -> int:
    slot_str = str(slot)
    if not slot_str.startswith("R"):
        return 0
    digits = "".join(ch for ch in slot_str if ch.isdigit())
    return int(digits[0]) if digits else 1


def prepare_slot_frame(slots: pd.DataFrame, season: int) -> pd.DataFrame:
    if "Season" in slots.columns:
        season_rows = slots.loc[slots["Season"] == season].copy()
        if season_rows.empty:
            season_rows = slots.loc[slots["Season"] == slots["Season"].max()].copy()
    else:
        season_rows = slots.copy()
    season_rows["RoundSort"] = season_rows["Slot"].map(_round_from_slot)
    return season_rows.sort_values(["RoundSort", "Slot"]).drop(columns=["RoundSort"]).reset_index(drop=True)


def build_seed_to_team_map(seeds: pd.DataFrame, season: int) -> dict[str, int]:
    season_seeds = seeds.loc[seeds["Season"] == season, ["Seed", "TeamID"]]
    if season_seeds.empty:
        raise ValueError(f"No tourney seeds found for season {season}.")
    return dict(zip(season_seeds["Seed"], season_seeds["TeamID"]))


def build_probability_lookup(prediction_rows: pd.DataFrame, probabilities: np.ndarray) -> dict[tuple[int, int], float]:
    lookup: dict[tuple[int, int], float] = {}
    for team_id, opp_id, prob in zip(
        prediction_rows["TeamID"],
        prediction_rows["TeamID_Opp"],
        probabilities,
    ):
        lookup[(int(team_id), int(opp_id))] = float(prob)
    return lookup


def matchup_probability(
    team_id: int,
    opp_id: int,
    probability_lookup: dict[tuple[int, int], float],
) -> float:
    if (team_id, opp_id) in probability_lookup:
        return probability_lookup[(team_id, opp_id)]
    if (opp_id, team_id) in probability_lookup:
        return 1.0 - probability_lookup[(opp_id, team_id)]
    raise KeyError(f"Missing probability for matchup ({team_id}, {opp_id}).")


def _public_pick_probability(
    team_id: int,
    opp_id: int,
    probability_lookup: dict[tuple[int, int], float],
    seed_numbers: dict[int, int],
    popularity_bias: float,
) -> float:
    base_prob = matchup_probability(team_id, opp_id, probability_lookup)
    seed_gap = seed_numbers[opp_id] - seed_numbers[team_id]
    # We mix model strength with seed-based chalk bias to mimic how office-pool opponents pick.
    seed_prior = 1.0 / (1.0 + math.exp(-0.45 * seed_gap))
    return float(np.clip((1 - popularity_bias) * base_prob + popularity_bias * seed_prior, 0.01, 0.99))


def simulate_bracket(
    slots: pd.DataFrame,
    seed_to_team: dict[str, int],
    probability_lookup: dict[tuple[int, int], float],
    seed_numbers: dict[int, int],
    rng: np.random.Generator,
    mode: str = "actual",
    popularity_bias: float = 0.35,
    contrarian: float = 0.0,
) -> BracketEntry:
    resolved_slots: dict[str, int] = {}
    picks: dict[str, int] = {}
    for row in slots.itertuples(index=False):
        strong = _lookup_team(row.StrongSeed, resolved_slots, seed_to_team)
        weak = _lookup_team(row.WeakSeed, resolved_slots, seed_to_team)
        win_prob = matchup_probability(strong, weak, probability_lookup)
        if mode == "actual":
            chosen = strong if rng.random() < win_prob else weak
        elif mode == "opponent":
            # Opponent brackets are intentionally a little more human and a little less optimal.
            public_prob = _public_pick_probability(
                strong,
                weak,
                probability_lookup,
                seed_numbers,
                popularity_bias=popularity_bias,
            )
            adjusted = np.clip(public_prob - contrarian * (public_prob - 0.5), 0.02, 0.98)
            chosen = strong if rng.random() < adjusted else weak
        elif mode == "favorite":
            chosen = strong if win_prob >= 0.5 else weak
        elif mode == "underdog":
            chosen = strong if win_prob < 0.5 else weak
        else:
            raise ValueError(f"Unsupported simulation mode '{mode}'.")

        resolved_slots[row.Slot] = chosen
        picks[row.Slot] = chosen
    return BracketEntry(picks_by_slot=picks, name=mode, strategy=mode)


def _team_selection_score(
    team_id: int,
    opp_id: int,
    round_num: int,
    probability_lookup: dict[tuple[int, int], float],
    seed_numbers: dict[int, int],
    profile: CandidateProfile,
) -> float:
    win_prob = matchup_probability(team_id, opp_id, probability_lookup)
    seed_team = seed_numbers[team_id]
    seed_opp = seed_numbers[opp_id]
    seed_gap = seed_opp - seed_team
    upset_edge = max(seed_team - seed_opp, 0)

    # This is the heart of the pool strategy: reward strong teams, but still pay for uniqueness
    # when the pool is big enough for leverage to matter.
    score = profile.favor_multiplier * win_prob
    score += profile.leverage_multiplier * (0.5 - abs(win_prob - 0.5))
    score += profile.upset_bonus * upset_edge
    if round_num >= 4:
        score += profile.championship_boost * win_prob
    if upset_edge > profile.max_seed_gap:
        score -= 10.0
    if seed_gap >= 0:
        score += 0.02 * seed_gap
    return score


def build_candidate_bracket(
    slots: pd.DataFrame,
    seed_to_team: dict[str, int],
    probability_lookup: dict[tuple[int, int], float],
    seed_numbers: dict[int, int],
    profile: CandidateProfile,
) -> BracketEntry:
    resolved_slots: dict[str, int] = {}
    picks: dict[str, int] = {}
    for row in slots.itertuples(index=False):
        strong = _lookup_team(row.StrongSeed, resolved_slots, seed_to_team)
        weak = _lookup_team(row.WeakSeed, resolved_slots, seed_to_team)
        round_num = _round_from_slot(row.Slot)
        strong_score = _team_selection_score(
            strong,
            weak,
            round_num,
            probability_lookup,
            seed_numbers,
            profile,
        )
        weak_score = _team_selection_score(
            weak,
            strong,
            round_num,
            probability_lookup,
            seed_numbers,
            profile,
        )
        chosen = strong if strong_score >= weak_score else weak
        resolved_slots[row.Slot] = chosen
        picks[row.Slot] = chosen

    return BracketEntry(
        picks_by_slot=picks,
        name=profile.name,
        strategy=(
            f"favor={profile.favor_multiplier:.2f},"
            f"leverage={profile.leverage_multiplier:.2f},"
            f"upset={profile.upset_bonus:.2f},"
            f"max_gap={profile.max_seed_gap},"
            f"late={profile.championship_boost:.2f}"
        ),
    )


def candidate_profiles_for_pool(pool_size: int) -> list[CandidateProfile]:
    # Smaller pools can stay closer to chalk. Bigger pools need more paths to first place.
    if pool_size <= 15:
        return [
            CandidateProfile("smart_chalk", 1.00, 0.08, 0.00, 2, 0.10),
            CandidateProfile("selective_upsets", 0.95, 0.16, 0.03, 4, 0.12),
            CandidateProfile("two_sweet16_swings", 0.92, 0.22, 0.05, 5, 0.14),
            CandidateProfile("elite8_leverage", 0.88, 0.30, 0.06, 6, 0.18),
            CandidateProfile("final4_swing", 0.84, 0.36, 0.07, 7, 0.24),
            CandidateProfile("title_game_swing", 0.80, 0.42, 0.08, 8, 0.30),
        ]
    return [
        CandidateProfile("smart_chalk", 1.00, 0.08, 0.00, 2, 0.10),
        CandidateProfile("selective_upsets", 0.93, 0.20, 0.05, 5, 0.15),
        CandidateProfile("elite8_leverage", 0.85, 0.32, 0.07, 7, 0.20),
        CandidateProfile("final4_swing", 0.78, 0.40, 0.09, 8, 0.28),
        CandidateProfile("title_game_swing", 0.72, 0.48, 0.10, 9, 0.34),
        CandidateProfile("high_variance", 0.66, 0.56, 0.11, 10, 0.40),
    ]


def score_bracket(
    entry: BracketEntry,
    actual: BracketEntry,
    slots: pd.DataFrame,
    scoring_by_round: tuple[int, ...] = DEFAULT_SCORING_BY_ROUND,
) -> int:
    total = 0
    round_lookup = {row.Slot: _round_from_slot(row.Slot) for row in slots.itertuples(index=False)}
    for slot, pick_team in entry.picks_by_slot.items():
        if actual.picks_by_slot.get(slot) == pick_team:
            round_num = round_lookup.get(slot, 1)
            total += scoring_by_round[max(0, min(round_num, len(scoring_by_round)) - 1)]
    return total


def optimize_bracket_for_pool(
    slots: pd.DataFrame,
    seed_to_team: dict[str, int],
    probability_lookup: dict[tuple[int, int], float],
    seed_numbers: dict[int, int],
    pool_size: int,
    simulations: int = 5000,
    random_state: int = 2026,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[BracketEntry, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    candidate_profiles = candidate_profiles_for_pool(pool_size)

    summaries: list[dict[str, float | str]] = []
    best_entry: BracketEntry | None = None
    best_win_rate = -1.0

    total_candidates = len(candidate_profiles)
    for candidate_index, profile in enumerate(candidate_profiles, start=1):
        if progress_callback is not None:
            progress_callback(
                f"[optimize] candidate {candidate_index}/{total_candidates}: "
                f"{profile.name} ({simulations} simulations)"
            )
        candidate = build_candidate_bracket(
            slots=slots,
            seed_to_team=seed_to_team,
            probability_lookup=probability_lookup,
            seed_numbers=seed_numbers,
            profile=profile,
        )

        wins = 0
        avg_score = 0.0
        checkpoints = {max(1, int(simulations * frac)) for frac in (0.25, 0.5, 0.75, 1.0)}
        for simulation_index in range(1, simulations + 1):
            actual = simulate_bracket(
                slots=slots,
                seed_to_team=seed_to_team,
                probability_lookup=probability_lookup,
                seed_numbers=seed_numbers,
                rng=rng,
                mode="actual",
            )
            hero_score = score_bracket(candidate, actual, slots)
            opp_scores = []
            for _ in range(max(pool_size - 1, 0)):
                opponent = simulate_bracket(
                    slots=slots,
                    seed_to_team=seed_to_team,
                    probability_lookup=probability_lookup,
                    seed_numbers=seed_numbers,
                    rng=rng,
                    mode="opponent",
                    contrarian=float(rng.choice([0.0, 0.1, 0.2, 0.35])),
                )
                opp_scores.append(score_bracket(opponent, actual, slots))
            avg_score += hero_score
            # We care about finishing first in the pool, not just posting a high expected score.
            if not opp_scores or hero_score >= max(opp_scores):
                wins += 1

            if progress_callback is not None and simulation_index in checkpoints:
                progress_callback(
                    f"[optimize] {profile.name}: "
                    f"{simulation_index}/{simulations} simulations complete"
                )

        win_rate = wins / simulations
        avg_score /= simulations
        summaries.append(
            {
                "candidate": candidate.name,
                "strategy": candidate.strategy,
                "pool_win_rate": win_rate,
                "average_score": avg_score,
            }
        )
        if win_rate > best_win_rate:
            best_win_rate = win_rate
            best_entry = candidate

        if progress_callback is not None:
            progress_callback(
                f"[optimize] {profile.name} done: pool_win_rate={win_rate:.4f}, "
                f"average_score={avg_score:.2f}"
            )

    if best_entry is None:
        raise RuntimeError("No candidate bracket was generated.")

    return best_entry, pd.DataFrame(summaries).sort_values("pool_win_rate", ascending=False)
