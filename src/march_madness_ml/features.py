from __future__ import annotations

import math

import pandas as pd

from .data import DataBundle, extract_seed_number


BASE_FEATURE_COLUMNS = [
    "WinPct",
    "Last10WinPct",
    "Last10AvgScoreDiff",
    "RecentFormDelta",
    "AvgScoreDiff",
    "MedianScoreDiff",
    "StdScoreDiff",
    "AvgPointsFor",
    "AvgPointsAgainst",
    "GamesPlayed",
    "Wins",
    "Losses",
    "SeedNum",
    "CloseGameWinPct",
    "Last30DayWinPct",
    "AvgFGPct",
    "AvgFG3Pct",
    "AvgFTPct",
    "AvgReboundMargin",
    "AvgAssistToTurnover",
    "AvgPossessions",
    "AvgOffRating",
    "AvgDefRating",
    "NetRating",
    "Last10OffRating",
    "Last10DefRating",
    "Last10NetRating",
    "StrengthOfScheduleWinPct",
    "StrengthOfScheduleMasseyRank",
    "OpponentAvgNetRating",
    "OpponentAvgWinPct",
    "AdjustedNetRating",
    "AdjustedLast10NetRating",
    "EloRating",
    "Last10EloDelta",
    "ConferenceWinPct",
    "ConferenceTourneyWinPct",
    "ConferenceTourneyWins",
    "ConferenceTourneyGames",
    "ConferenceAvgWinPct",
    "ConferenceAvgMasseyRank",
    "MasseyMedianRank",
    "MasseyMeanRank",
    "MasseyBestRank",
    "MasseySystemsCount",
]


def _two_sided_team_game_rows(games: pd.DataFrame) -> pd.DataFrame:
    # We mirror every game so each team gets its own row. That makes season-level aggregation
    # much easier than constantly splitting winner and loser logic later.
    win_side = games[
        ["Season", "DayNum", "WTeamID", "LTeamID", "WScore", "LScore"]
    ].rename(
        columns={
            "WTeamID": "TeamID",
            "LTeamID": "OppTeamID",
            "WScore": "TeamScore",
            "LScore": "OppScore",
        }
    )
    win_side["Win"] = 1

    loss_side = games[
        ["Season", "DayNum", "LTeamID", "WTeamID", "LScore", "WScore"]
    ].rename(
        columns={
            "LTeamID": "TeamID",
            "WTeamID": "OppTeamID",
            "LScore": "TeamScore",
            "WScore": "OppScore",
        }
    )
    loss_side["Win"] = 0

    out = pd.concat([win_side, loss_side], ignore_index=True)
    out["ScoreDiff"] = out["TeamScore"] - out["OppScore"]
    out["CloseGame"] = out["ScoreDiff"].abs() <= 5
    return out


def _detailed_team_game_rows(detailed_results: pd.DataFrame | None) -> pd.DataFrame | None:
    if detailed_results is None:
        return None

    # Same idea as the compact game rows, but with possession-ish stats attached.
    win_side = detailed_results[
        [
            "Season",
            "DayNum",
            "WTeamID",
            "LTeamID",
            "WScore",
            "LScore",
            "WFGM",
            "WFGA",
            "WFGM3",
            "WFGA3",
            "WFTM",
            "WFTA",
            "WOR",
            "WDR",
            "WAst",
            "WTO",
            "LOR",
            "LDR",
        ]
    ].rename(
        columns={
            "WTeamID": "TeamID",
            "LTeamID": "OppTeamID",
            "WScore": "TeamScore",
            "LScore": "OppScore",
            "WFGM": "FGM",
            "WFGA": "FGA",
            "WFGM3": "FGM3",
            "WFGA3": "FGA3",
            "WFTM": "FTM",
            "WFTA": "FTA",
            "WOR": "OR",
            "WDR": "DR",
            "WAst": "Ast",
            "WTO": "TO",
            "LOR": "OppOR",
            "LDR": "OppDR",
        }
    )

    loss_side = detailed_results[
        [
            "Season",
            "DayNum",
            "LTeamID",
            "WTeamID",
            "LScore",
            "WScore",
            "LFGM",
            "LFGA",
            "LFGM3",
            "LFGA3",
            "LFTM",
            "LFTA",
            "LOR",
            "LDR",
            "LAst",
            "LTO",
            "WOR",
            "WDR",
        ]
    ].rename(
        columns={
            "LTeamID": "TeamID",
            "WTeamID": "OppTeamID",
            "LScore": "TeamScore",
            "WScore": "OppScore",
            "LFGM": "FGM",
            "LFGA": "FGA",
            "LFGM3": "FGM3",
            "LFGA3": "FGA3",
            "LFTM": "FTM",
            "LFTA": "FTA",
            "LOR": "OR",
            "LDR": "DR",
            "LAst": "Ast",
            "LTO": "TO",
            "WOR": "OppOR",
            "WDR": "OppDR",
        }
    )

    out = pd.concat([win_side, loss_side], ignore_index=True)
    out["FGPct"] = out["FGM"] / out["FGA"].where(out["FGA"] != 0)
    out["FG3Pct"] = out["FGM3"] / out["FGA3"].where(out["FGA3"] != 0)
    out["FTPct"] = out["FTM"] / out["FTA"].where(out["FTA"] != 0)
    out["ReboundMargin"] = (out["OR"] + out["DR"]) - (out["OppOR"] + out["OppDR"])
    out["AssistToTurnover"] = out["Ast"] / out["TO"].where(out["TO"] != 0)
    out["Possessions"] = out["FGA"] - out["OR"] + out["TO"] + (0.475 * out["FTA"])
    return out


def _build_detailed_season_features(bundle: DataBundle) -> pd.DataFrame | None:
    detailed_games = _detailed_team_game_rows(bundle.regular_season_detailed_results)
    if detailed_games is None:
        return None

    detailed = (
        detailed_games.groupby(["Season", "TeamID"], as_index=False)
        .agg(
            AvgFGPct=("FGPct", "mean"),
            AvgFG3Pct=("FG3Pct", "mean"),
            AvgFTPct=("FTPct", "mean"),
            AvgReboundMargin=("ReboundMargin", "mean"),
            AvgAssistToTurnover=("AssistToTurnover", "mean"),
            AvgPossessions=("Possessions", "mean"),
        )
    )
    return detailed


def _build_last10_basic_features(games: pd.DataFrame) -> pd.DataFrame:
    last10 = (
        games.sort_values(["Season", "TeamID", "DayNum"])
        .groupby(["Season", "TeamID"], group_keys=False)
        .tail(10)
    )
    return (
        last10.groupby(["Season", "TeamID"], as_index=False)
        .agg(
            Last10WinPct=("Win", "mean"),
            Last10AvgScoreDiff=("ScoreDiff", "mean"),
        )
    )


def _build_last10_detailed_features(bundle: DataBundle) -> pd.DataFrame | None:
    detailed_games = _detailed_team_game_rows(bundle.regular_season_detailed_results)
    if detailed_games is None:
        return None

    # We treat the last 10 games as a quick momentum snapshot instead of a replacement
    # for the full-season baseline.
    last10 = (
        detailed_games.sort_values(["Season", "TeamID", "DayNum"])
        .groupby(["Season", "TeamID"], group_keys=False)
        .tail(10)
        .copy()
    )
    last10["OffRating"] = (
        100.0
        * last10["TeamScore"]
        / last10["Possessions"].where(last10["Possessions"] != 0)
    ).fillna(0.0)
    last10["DefRating"] = (
        100.0
        * last10["OppScore"]
        / last10["Possessions"].where(last10["Possessions"] != 0)
    ).fillna(0.0)
    return (
        last10.groupby(["Season", "TeamID"], as_index=False)
        .agg(
            Last10OffRating=("OffRating", "mean"),
            Last10DefRating=("DefRating", "mean"),
        )
    )


def _build_conference_features(bundle: DataBundle, games: pd.DataFrame) -> pd.DataFrame | None:
    if bundle.team_conferences is None:
        return None

    conf = bundle.team_conferences[["Season", "TeamID", "ConfAbbrev"]].drop_duplicates()
    conference_games = (
        games.merge(conf, on=["Season", "TeamID"], how="left")
        .merge(
            conf.rename(columns={"TeamID": "OppTeamID", "ConfAbbrev": "OppConfAbbrev"}),
            on=["Season", "OppTeamID"],
            how="left",
        )
    )
    conference_games = conference_games.loc[
        conference_games["ConfAbbrev"].notna()
        & (conference_games["ConfAbbrev"] == conference_games["OppConfAbbrev"])
    ].copy()

    if conference_games.empty:
        return conf

    return conference_games.groupby(["Season", "TeamID"], as_index=False).agg(
        ConferenceWinPct=("Win", "mean"),
    )


def _build_conference_tourney_features(bundle: DataBundle) -> pd.DataFrame | None:
    if bundle.conference_tourney_games is None:
        return None

    wins = bundle.conference_tourney_games[["Season", "WTeamID"]].rename(columns={"WTeamID": "TeamID"})
    wins["ConferenceTourneyWin"] = 1
    losses = bundle.conference_tourney_games[["Season", "LTeamID"]].rename(columns={"LTeamID": "TeamID"})
    losses["ConferenceTourneyWin"] = 0
    games = pd.concat([wins, losses], ignore_index=True)

    return games.groupby(["Season", "TeamID"], as_index=False).agg(
        ConferenceTourneyGames=("ConferenceTourneyWin", "size"),
        ConferenceTourneyWins=("ConferenceTourneyWin", "sum"),
        ConferenceTourneyWinPct=("ConferenceTourneyWin", "mean"),
    )


def _build_massey_features(bundle: DataBundle) -> pd.DataFrame | None:
    if bundle.massey_ordinals is None:
        return None

    massey = bundle.massey_ordinals.copy()
    # Only keep each system's latest view of the team for that season.
    max_day = massey.groupby("Season")["RankingDayNum"].transform("max")
    latest = massey.loc[massey["RankingDayNum"] == max_day].copy()
    return (
        latest.groupby(["Season", "TeamID"], as_index=False)
        .agg(
            MasseyMedianRank=("OrdinalRank", "median"),
            MasseyMeanRank=("OrdinalRank", "mean"),
            MasseyBestRank=("OrdinalRank", "min"),
            MasseySystemsCount=("SystemName", "nunique"),
        )
    )


def _expected_elo_score(team_rating: float, opp_rating: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, (opp_rating - team_rating) / 400.0))


def _build_elo_features(bundle: DataBundle) -> pd.DataFrame:
    games = bundle.regular_season_results.sort_values(["Season", "DayNum"]).reset_index(drop=True)
    ratings: dict[tuple[int, int], float] = {}
    last10_changes: dict[tuple[int, int], list[float]] = {}

    def get_rating(season: int, team_id: int) -> float:
        return ratings.get((season, team_id), 1500.0)

    def record_delta(season: int, team_id: int, delta: float) -> None:
        key = (season, team_id)
        history = last10_changes.setdefault(key, [])
        history.append(delta)
        if len(history) > 10:
            del history[0]

    # Elo gives us one running strength signal that updates in chronological order.
    for row in games.itertuples(index=False):
        season = int(row.Season)
        winner = int(row.WTeamID)
        loser = int(row.LTeamID)
        winner_rating = get_rating(season, winner)
        loser_rating = get_rating(season, loser)
        expected_winner = _expected_elo_score(winner_rating, loser_rating)
        margin = max(int(row.WScore) - int(row.LScore), 1)
        k = 20.0 * math.log1p(margin)
        winner_delta = k * (1.0 - expected_winner)
        loser_delta = -winner_delta
        ratings[(season, winner)] = winner_rating + winner_delta
        ratings[(season, loser)] = loser_rating + loser_delta
        record_delta(season, winner, winner_delta)
        record_delta(season, loser, loser_delta)

    rows = []
    for (season, team_id), rating in ratings.items():
        history = last10_changes.get((season, team_id), [])
        rows.append(
            {
                "Season": season,
                "TeamID": team_id,
                "EloRating": rating,
                "Last10EloDelta": float(sum(history)),
            }
        )
    return pd.DataFrame(rows)


def build_team_season_features(bundle: DataBundle) -> pd.DataFrame:
    games = _two_sided_team_game_rows(bundle.regular_season_results).sort_values(
        ["Season", "TeamID", "DayNum"]
    )
    games["SeasonMaxDay"] = games.groupby("Season")["DayNum"].transform("max")
    games["IsLast30Days"] = games["DayNum"] >= (games["SeasonMaxDay"] - 30)

    team_features = (
        games.groupby(["Season", "TeamID"], as_index=False)
        .agg(
            GamesPlayed=("Win", "size"),
            Wins=("Win", "sum"),
            AvgPointsFor=("TeamScore", "mean"),
            AvgPointsAgainst=("OppScore", "mean"),
            AvgScoreDiff=("ScoreDiff", "mean"),
            MedianScoreDiff=("ScoreDiff", "median"),
            StdScoreDiff=("ScoreDiff", "std"),
        )
    )
    team_features["Losses"] = team_features["GamesPlayed"] - team_features["Wins"]
    team_features["WinPct"] = team_features["Wins"] / team_features["GamesPlayed"]
    team_features["StdScoreDiff"] = team_features["StdScoreDiff"].fillna(0.0)

    close_game = (
        games.loc[games["CloseGame"]]
        .groupby(["Season", "TeamID"])["Win"]
        .mean()
        .rename("CloseGameWinPct")
        .reset_index()
    )
    last10_basic = _build_last10_basic_features(games)
    last_30_days = (
        games.loc[games["IsLast30Days"]]
        .groupby(["Season", "TeamID"])["Win"]
        .mean()
        .rename("Last30DayWinPct")
        .reset_index()
    )

    seeds = bundle.tourney_seeds[["Season", "TeamID", "Seed"]].copy()
    seeds["SeedNum"] = extract_seed_number(seeds["Seed"])
    detailed_features = _build_detailed_season_features(bundle)
    last10_detailed_features = _build_last10_detailed_features(bundle)
    massey_features = _build_massey_features(bundle)
    elo_features = _build_elo_features(bundle)
    conference_features = _build_conference_features(bundle, games)
    conference_tourney_features = _build_conference_tourney_features(bundle)

    # Start with the stable season-long stats, then layer on optional signals afterward.
    team_features = (
        team_features.merge(close_game, on=["Season", "TeamID"], how="left")
        .merge(last10_basic, on=["Season", "TeamID"], how="left")
        .merge(last_30_days, on=["Season", "TeamID"], how="left")
        .merge(bundle.teams[["TeamID", "TeamName"]], on="TeamID", how="left")
        .merge(seeds[["Season", "TeamID", "Seed", "SeedNum"]], on=["Season", "TeamID"], how="left")
    )
    if detailed_features is not None:
        team_features = team_features.merge(detailed_features, on=["Season", "TeamID"], how="left")
    if last10_detailed_features is not None:
        team_features = team_features.merge(last10_detailed_features, on=["Season", "TeamID"], how="left")
    if massey_features is not None:
        team_features = team_features.merge(massey_features, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(elo_features, on=["Season", "TeamID"], how="left")
    if conference_features is not None:
        team_features = team_features.merge(conference_features, on=["Season", "TeamID"], how="left")
    if conference_tourney_features is not None:
        team_features = team_features.merge(conference_tourney_features, on=["Season", "TeamID"], how="left")
    team_features["CloseGameWinPct"] = team_features["CloseGameWinPct"].fillna(team_features["WinPct"])
    team_features["Last10WinPct"] = team_features["Last10WinPct"].fillna(team_features["WinPct"])
    team_features["Last10AvgScoreDiff"] = team_features["Last10AvgScoreDiff"].fillna(team_features["AvgScoreDiff"])
    team_features["Last30DayWinPct"] = team_features["Last30DayWinPct"].fillna(team_features["WinPct"])
    # These columns are optional in the raw data, so zero is our neutral fallback.
    fill_from_zero = [
        "AvgFGPct",
        "AvgFG3Pct",
        "AvgFTPct",
        "AvgReboundMargin",
        "AvgAssistToTurnover",
        "AvgPossessions",
        "Last10OffRating",
    ]
    for column in fill_from_zero:
        if column in team_features.columns:
            team_features[column] = team_features[column].fillna(0.0)

    # Higher rank numbers are worse, so missing rank data gets a deliberately pessimistic fill.
    for column in ["MasseyMedianRank", "MasseyMeanRank", "MasseyBestRank"]:
        if column in team_features.columns:
            team_features[column] = team_features[column].fillna(400.0)
        else:
            team_features[column] = 400.0
    if "MasseySystemsCount" in team_features.columns:
        team_features["MasseySystemsCount"] = team_features["MasseySystemsCount"].fillna(0.0)
    else:
        team_features["MasseySystemsCount"] = 0.0
    team_features["EloRating"] = team_features["EloRating"].fillna(1500.0)
    team_features["Last10EloDelta"] = team_features["Last10EloDelta"].fillna(0.0)

    if "AvgPossessions" in team_features.columns:
        team_features["AvgOffRating"] = (
            100.0 * team_features["AvgPointsFor"] / team_features["AvgPossessions"].where(team_features["AvgPossessions"] != 0)
        ).fillna(0.0)
        team_features["AvgDefRating"] = (
            100.0 * team_features["AvgPointsAgainst"] / team_features["AvgPossessions"].where(team_features["AvgPossessions"] != 0)
        ).fillna(0.0)
    else:
        team_features["AvgOffRating"] = 0.0
        team_features["AvgDefRating"] = 0.0

    team_features["NetRating"] = team_features["AvgOffRating"] - team_features["AvgDefRating"]
    if "Last10OffRating" not in team_features.columns:
        team_features["Last10OffRating"] = team_features["AvgOffRating"]
    if "Last10DefRating" not in team_features.columns:
        team_features["Last10DefRating"] = team_features["AvgDefRating"]
    last10_def_fallback = (
        team_features["AvgDefRating"] + (team_features["AvgScoreDiff"] - team_features["Last10AvgScoreDiff"])
    )
    team_features["Last10DefRating"] = team_features["Last10DefRating"].fillna(last10_def_fallback)
    team_features["Last10NetRating"] = team_features["Last10OffRating"] - team_features["Last10DefRating"]
    team_features["RecentFormDelta"] = team_features["Last10AvgScoreDiff"] - team_features["AvgScoreDiff"]

    for column in [
        "ConferenceWinPct",
        "ConferenceTourneyWinPct",
        "ConferenceTourneyWins",
        "ConferenceTourneyGames",
    ]:
        if column in team_features.columns:
            team_features[column] = team_features[column].fillna(0.0)
        else:
            team_features[column] = 0.0

    # Strength-of-schedule is based on who a team actually played, not just how the team performed.
    opponent_strength = (
        games[["Season", "TeamID", "OppTeamID"]]
        .merge(
            team_features[["Season", "TeamID", "WinPct", "MasseyMeanRank"]].rename(
                columns={
                    "TeamID": "OppTeamID",
                    "WinPct": "OppSeasonWinPct",
                    "MasseyMeanRank": "OppSeasonMasseyMeanRank",
                }
            ),
            on=["Season", "OppTeamID"],
            how="left",
        )
        .groupby(["Season", "TeamID"], as_index=False)
        .agg(
            StrengthOfScheduleWinPct=("OppSeasonWinPct", "mean"),
            StrengthOfScheduleMasseyRank=("OppSeasonMasseyMeanRank", "mean"),
        )
    )
    team_features = team_features.merge(opponent_strength, on=["Season", "TeamID"], how="left")
    team_features["StrengthOfScheduleWinPct"] = team_features["StrengthOfScheduleWinPct"].fillna(
        team_features["WinPct"].mean()
    )
    team_features["StrengthOfScheduleMasseyRank"] = team_features["StrengthOfScheduleMasseyRank"].fillna(200.0)

    # This gives us a second opponent context signal that leans on net rating instead of raw wins.
    opponent_quality = (
        games[["Season", "TeamID", "OppTeamID"]]
        .merge(
            team_features[["Season", "TeamID", "NetRating", "WinPct"]].rename(
                columns={
                    "TeamID": "OppTeamID",
                    "NetRating": "OppSeasonNetRating",
                    "WinPct": "OppSeasonWinPct2",
                }
            ),
            on=["Season", "OppTeamID"],
            how="left",
        )
        .groupby(["Season", "TeamID"], as_index=False)
        .agg(
            OpponentAvgNetRating=("OppSeasonNetRating", "mean"),
            OpponentAvgWinPct=("OppSeasonWinPct2", "mean"),
        )
    )
    team_features = team_features.merge(opponent_quality, on=["Season", "TeamID"], how="left")
    team_features["OpponentAvgNetRating"] = team_features["OpponentAvgNetRating"].fillna(0.0)
    team_features["OpponentAvgWinPct"] = team_features["OpponentAvgWinPct"].fillna(team_features["WinPct"].mean())
    team_features["AdjustedNetRating"] = team_features["NetRating"] + team_features["OpponentAvgNetRating"]
    team_features["AdjustedLast10NetRating"] = (
        team_features["Last10NetRating"] + team_features["OpponentAvgNetRating"]
    )

    if bundle.team_conferences is not None:
        conf = bundle.team_conferences[["Season", "TeamID", "ConfAbbrev"]].drop_duplicates()
        team_features = team_features.merge(conf, on=["Season", "TeamID"], how="left")
        conference_averages = (
            team_features.groupby(["Season", "ConfAbbrev"], as_index=False)
            .agg(
                ConferenceAvgWinPct=("WinPct", "mean"),
                ConferenceAvgMasseyRank=("MasseyMeanRank", "mean"),
            )
        )
        team_features = team_features.merge(conference_averages, on=["Season", "ConfAbbrev"], how="left")
        team_features = team_features.drop(columns=["ConfAbbrev"])
    else:
        team_features["ConferenceAvgWinPct"] = 0.0
        team_features["ConferenceAvgMasseyRank"] = 200.0
    team_features["ConferenceAvgWinPct"] = team_features["ConferenceAvgWinPct"].fillna(0.0)
    team_features["ConferenceAvgMasseyRank"] = team_features["ConferenceAvgMasseyRank"].fillna(200.0)
    return team_features.sort_values(["Season", "TeamID"]).reset_index(drop=True)


def _rename_feature_columns(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    feature_cols = BASE_FEATURE_COLUMNS
    rename_map = {col: f"{col}{suffix}" for col in feature_cols}
    keep_cols = ["Season", "TeamID", "TeamName", *feature_cols]
    return df[keep_cols].rename(columns=rename_map)


def build_historical_matchups(team_features: pd.DataFrame, tourney_results: pd.DataFrame) -> pd.DataFrame:
    team_side = _rename_feature_columns(team_features, "")
    opp_side = _rename_feature_columns(team_features, "_Opp").rename(
        columns={"TeamID": "OppTeamID", "TeamName": "OppTeamName"}
    )

    wins = tourney_results[["Season", "WTeamID", "LTeamID"]].rename(
        columns={"WTeamID": "TeamID", "LTeamID": "OppTeamID"}
    )
    wins["Target"] = 1

    losses = tourney_results[["Season", "LTeamID", "WTeamID"]].rename(
        columns={"LTeamID": "TeamID", "WTeamID": "OppTeamID"}
    )
    losses["Target"] = 0

    games = pd.concat([wins, losses], ignore_index=True)
    matchup = (
        games.merge(team_side, on=["Season", "TeamID"], how="inner")
        .merge(opp_side, on=["Season", "OppTeamID"], how="inner")
        .copy()
    )

    # The model mostly learns from relative strength, so we convert paired team stats into deltas.
    diff_pairs = [(column, f"{column}_Opp") for column in BASE_FEATURE_COLUMNS if column not in {"Wins", "Losses"}]
    for left, right in diff_pairs:
        matchup[f"{left}Diff"] = matchup[left] - matchup[right]

    matchup["SeedUpsetDelta"] = matchup["SeedNum"] - matchup["SeedNum_Opp"]
    matchup["SeedChalkEdge"] = matchup["SeedNum_Opp"] - matchup["SeedNum"]
    matchup["NetRatingDiff"] = matchup["NetRating"] - matchup["NetRating_Opp"]
    matchup["Last10NetRatingDiff"] = matchup["Last10NetRating"] - matchup["Last10NetRating_Opp"]
    matchup["AdjustedNetRatingDiff"] = matchup["AdjustedNetRating"] - matchup["AdjustedNetRating_Opp"]
    matchup["AdjustedLast10NetRatingDiff"] = (
        matchup["AdjustedLast10NetRating"] - matchup["AdjustedLast10NetRating_Opp"]
    )
    matchup["EloRatingDiff"] = matchup["EloRating"] - matchup["EloRating_Opp"]
    matchup["Last10EloDeltaDiff"] = matchup["Last10EloDelta"] - matchup["Last10EloDelta_Opp"]
    matchup["OffVsOppDefEdge"] = matchup["AvgOffRating"] - matchup["AvgDefRating_Opp"]
    matchup["DefVsOppOffEdge"] = matchup["AvgDefRating_Opp"] - matchup["AvgDefRating"]
    matchup["TempoGap"] = matchup["AvgPossessions"] - matchup["AvgPossessions_Opp"]
    matchup["ConferenceStrengthDiff"] = matchup["ConferenceAvgWinPct"] - matchup["ConferenceAvgWinPct_Opp"]
    matchup["ScheduleStrengthDiff"] = matchup["StrengthOfScheduleWinPct"] - matchup["StrengthOfScheduleWinPct_Opp"]
    matchup["OpponentQualityDiff"] = matchup["OpponentAvgNetRating"] - matchup["OpponentAvgNetRating_Opp"]
    return matchup.dropna().reset_index(drop=True)


def build_current_season_field(team_features: pd.DataFrame, season: int) -> pd.DataFrame:
    field = team_features.loc[team_features["Season"] == season].copy()
    if field.empty:
        raise ValueError(f"No team feature rows found for season {season}.")
    if field["SeedNum"].isna().all():
        raise ValueError(
            f"Season {season} has no seeded teams in MNCAATourneySeeds.csv. "
            "Add the 2026 seed data to data/raw/ before running the bracket pipeline."
        )
    return field.dropna(subset=["SeedNum"]).reset_index(drop=True)


def build_prediction_rows(field: pd.DataFrame) -> pd.DataFrame:
    left = field.add_suffix("")
    right = field.add_suffix("_Opp")
    left["join_key"] = 1
    right["join_key"] = 1
    # Cross join every tournament team against every other team so the simulator can ask for
    # any hypothetical matchup it needs.
    rows = left.merge(right, on="join_key", how="inner").drop(columns=["join_key"])
    rows = rows.loc[rows["TeamID"] != rows["TeamID_Opp"]].copy()

    diff_cols = [column for column in BASE_FEATURE_COLUMNS if column not in {"Wins", "Losses"}]
    for col in diff_cols:
        rows[f"{col}Diff"] = rows[col] - rows[f"{col}_Opp"]

    rows["SeedUpsetDelta"] = rows["SeedNum"] - rows["SeedNum_Opp"]
    rows["SeedChalkEdge"] = rows["SeedNum_Opp"] - rows["SeedNum"]
    rows["NetRatingDiff"] = rows["NetRating"] - rows["NetRating_Opp"]
    rows["Last10NetRatingDiff"] = rows["Last10NetRating"] - rows["Last10NetRating_Opp"]
    rows["AdjustedNetRatingDiff"] = rows["AdjustedNetRating"] - rows["AdjustedNetRating_Opp"]
    rows["AdjustedLast10NetRatingDiff"] = rows["AdjustedLast10NetRating"] - rows["AdjustedLast10NetRating_Opp"]
    rows["EloRatingDiff"] = rows["EloRating"] - rows["EloRating_Opp"]
    rows["Last10EloDeltaDiff"] = rows["Last10EloDelta"] - rows["Last10EloDelta_Opp"]
    rows["OffVsOppDefEdge"] = rows["AvgOffRating"] - rows["AvgDefRating_Opp"]
    rows["DefVsOppOffEdge"] = rows["AvgDefRating_Opp"] - rows["AvgDefRating"]
    rows["TempoGap"] = rows["AvgPossessions"] - rows["AvgPossessions_Opp"]
    rows["ConferenceStrengthDiff"] = rows["ConferenceAvgWinPct"] - rows["ConferenceAvgWinPct_Opp"]
    rows["ScheduleStrengthDiff"] = rows["StrengthOfScheduleWinPct"] - rows["StrengthOfScheduleWinPct_Opp"]
    rows["OpponentQualityDiff"] = rows["OpponentAvgNetRating"] - rows["OpponentAvgNetRating_Opp"]
    return rows.reset_index(drop=True)


def feature_columns() -> list[str]:
    return [
        "WinPctDiff",
        "Last10WinPctDiff",
        "Last10AvgScoreDiffDiff",
        "RecentFormDeltaDiff",
        "AvgScoreDiffDiff",
        "MedianScoreDiffDiff",
        "StdScoreDiffDiff",
        "AvgPointsForDiff",
        "AvgPointsAgainstDiff",
        "GamesPlayedDiff",
        "SeedNumDiff",
        "CloseGameWinPctDiff",
        "Last30DayWinPctDiff",
        "AvgFGPctDiff",
        "AvgFG3PctDiff",
        "AvgFTPctDiff",
        "AvgReboundMarginDiff",
        "AvgAssistToTurnoverDiff",
        "AvgPossessionsDiff",
        "AvgOffRatingDiff",
        "AvgDefRatingDiff",
        "NetRatingDiff",
        "Last10OffRatingDiff",
        "Last10DefRatingDiff",
        "Last10NetRatingDiff",
        "StrengthOfScheduleWinPctDiff",
        "StrengthOfScheduleMasseyRankDiff",
        "OpponentAvgNetRatingDiff",
        "OpponentAvgWinPctDiff",
        "AdjustedNetRatingDiff",
        "AdjustedLast10NetRatingDiff",
        "EloRatingDiff",
        "Last10EloDeltaDiff",
        "ConferenceWinPctDiff",
        "ConferenceTourneyWinPctDiff",
        "ConferenceTourneyWinsDiff",
        "ConferenceTourneyGamesDiff",
        "ConferenceAvgWinPctDiff",
        "ConferenceAvgMasseyRankDiff",
        "MasseyMedianRankDiff",
        "MasseyMeanRankDiff",
        "MasseyBestRankDiff",
        "MasseySystemsCountDiff",
        "OffVsOppDefEdge",
        "DefVsOppOffEdge",
        "TempoGap",
        "ConferenceStrengthDiff",
        "ScheduleStrengthDiff",
        "OpponentQualityDiff",
        "SeedUpsetDelta",
        "SeedChalkEdge",
    ]
