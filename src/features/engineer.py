"""silver.team_game_logs -> gold.matchup_features / gold.matchup_labels.

Pure pandas, no Spark/Delta I/O, so it runs in plain pytest against small
fixture DataFrames (see tests/test_features_no_leakage.py, tests/test_elo.py)
-- build_gold.py is the thin Databricks entrypoint that wraps this with
spark.table(...)/toPandas()/write.

Leakage rule (PLAN.md section 3, non-negotiable): every feature must be
computable using only games strictly before game_date. Every rolling/
cumulative stat below is shifted by one game before the window is taken,
so a game's own result never contributes to its own features.
"""

import numpy as np
import pandas as pd

ELO_BASE_RATING = 1500.0
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 100.0
H2H_TRAILING_SEASONS = 3


def _rolling_shifted_mean(series: pd.Series, window: int) -> pd.Series:
    """Mean of the trailing `window` games strictly before the current one."""
    return series.shift(1).rolling(window, min_periods=1).mean()


def _win_streak_before_game(wins: pd.Series) -> pd.Series:
    """Signed streak entering each game (positive = win streak, negative = loss
    streak), based only on games strictly before it in `wins`'s order."""
    streak_entering = []
    current = 0
    for w in wins:
        streak_entering.append(current)
        current = (current + 1 if current >= 0 else 1) if w else current - 1 if current <= 0 else -1
    return pd.Series(streak_entering, index=wins.index, dtype="int64")


def compute_current_streak(wins: pd.Series) -> int:
    """Signed streak *after* the last game in `wins` -- the value a team
    carries into its next, not-yet-played game. Same increment rule as
    _win_streak_before_game, just returning the final state instead of
    the per-game history of it."""
    current = 0
    for w in wins:
        current = (current + 1 if current >= 0 else 1) if w else current - 1 if current <= 0 else -1
    return current


def _add_rolling_and_streak_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["team_id", "game_date", "game_id"]).copy()
    by_team = df.groupby("team_id", group_keys=False)

    df["rolling_ppg_5"] = by_team["pts"].transform(lambda s: _rolling_shifted_mean(s, 5))
    df["rolling_ppg_10"] = by_team["pts"].transform(lambda s: _rolling_shifted_mean(s, 10))
    df["rolling_oppg_5"] = by_team["opp_pts"].transform(lambda s: _rolling_shifted_mean(s, 5))
    df["rolling_oppg_10"] = by_team["opp_pts"].transform(lambda s: _rolling_shifted_mean(s, 10))

    net_per_game = df["pts"] - df["opp_pts"]
    df["rolling_net_rating_10"] = (
        net_per_game.groupby(df["team_id"]).transform(lambda s: _rolling_shifted_mean(s, 10))
    )

    df["win_pct_season_to_date"] = df.groupby(["team_id", "season"])["win"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    df["win_streak"] = by_team["win"].transform(_win_streak_before_game)

    df["rest_days"] = (
        df.groupby("team_id")["game_date"]
        .transform(lambda s: (s - s.shift(1)).dt.days)
    )
    df["is_back_to_back"] = df["rest_days"] == 1

    return df


def _add_h2h_win_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Historical head-to-head win % vs. this specific opponent, trailing
    H2H_TRAILING_SEASONS seasons (current season's start year and the two
    before it), strictly before game_date. O(n^2) per team -- fine at this
    data scale (thousands of rows/team, not millions)."""
    df = df.copy()
    season_start_year = df["season"].str.slice(0, 4).astype(int)

    h2h = pd.Series(index=df.index, dtype="float64")
    for _team_id, team_rows in df.groupby("team_id"):
        for idx, row in team_rows.iterrows():
            window = team_rows[
                (team_rows["opponent_id"] == row["opponent_id"])
                & (team_rows["game_date"] < row["game_date"])
                & (
                    season_start_year.loc[team_rows.index]
                    >= season_start_year.loc[idx] - (H2H_TRAILING_SEASONS - 1)
                )
            ]
            h2h.loc[idx] = window["win"].mean() if len(window) else np.nan
    df["h2h_win_pct_last_3yr"] = h2h
    return df


def _elo_walk(df: pd.DataFrame) -> tuple[dict[tuple, float], dict[int, float]]:
    """Sequential Elo update in chronological game order across the whole
    league. Returns (pre_game_rating by (game_id, team_id), final ratings
    by team_id after the last game in df) -- the same walk, two views.

    Neutral-site games (NBA Cup, overseas) list both teams as away, so they
    have no is_home row. One side is picked to drive the update and no home
    advantage is applied."""
    one_row_per_game = (
        df.sort_values(["is_home", "team_id"], ascending=[False, True])
        .drop_duplicates(subset="game_id", keep="first")
        .sort_values(["game_date", "game_id"])
    )

    ratings: dict[int, float] = {}
    pre_game_rating: dict[tuple, float] = {}

    for row in one_row_per_game.itertuples():
        home_id, away_id = row.team_id, row.opponent_id
        home_elo = ratings.get(home_id, ELO_BASE_RATING)
        away_elo = ratings.get(away_id, ELO_BASE_RATING)

        pre_game_rating[(row.game_id, home_id)] = home_elo
        pre_game_rating[(row.game_id, away_id)] = away_elo

        advantage = ELO_HOME_ADVANTAGE if row.is_home else 0.0
        expected_home = 1.0 / (
            1.0 + 10 ** (-((home_elo + advantage) - away_elo) / 400.0)
        )
        actual_home = 1.0 if row.win else 0.0

        ratings[home_id] = home_elo + ELO_K * (actual_home - expected_home)
        ratings[away_id] = away_elo + ELO_K * ((1.0 - actual_home) - (1.0 - expected_home))

    return pre_game_rating, ratings


def compute_elo_ratings(df: pd.DataFrame) -> pd.Series:
    """Pre-game Elo rating for every (game_id, team_id) row -- the rating
    used as a feature for a game is always its value *before* that game
    is played."""
    pre_game_rating, _final_ratings = _elo_walk(df)
    keys = zip(df["game_id"], df["team_id"], strict=False)
    return pd.Series(
        [pre_game_rating[key] for key in keys],
        index=df.index,
        dtype="float64",
    )


def compute_final_elo_ratings(df: pd.DataFrame) -> dict[int, float]:
    """Each team's Elo rating after the most recent game in df -- the
    pre-game value to use for that team's *next*, not-yet-played game."""
    _pre_game_rating, final_ratings = _elo_walk(df)
    return final_ratings


def build_matchup_features(team_game_logs: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team_id), gold.matchup_features per PLAN.md section 3."""
    df = _add_rolling_and_streak_features(team_game_logs)
    df = _add_h2h_win_pct(df)
    df["elo_rating"] = compute_elo_ratings(df)

    cols = [
        "game_id", "team_id", "game_date",
        "rolling_ppg_5", "rolling_ppg_10", "rolling_oppg_5", "rolling_oppg_10",
        "rolling_net_rating_10", "win_pct_season_to_date", "win_streak",
        "rest_days", "is_back_to_back", "is_home", "h2h_win_pct_last_3yr",
        "elo_rating",
    ]
    return df[cols].reset_index(drop=True)


def build_matchup_labels(team_game_logs: pd.DataFrame) -> pd.DataFrame:
    """One row per game_id, gold.matchup_labels per PLAN.md section 3."""
    home = team_game_logs[team_game_logs["is_home"]]
    labels = pd.DataFrame(
        {
            "game_id": home["game_id"],
            "home_team_id": home["team_id"],
            "away_team_id": home["opponent_id"],
            "home_win": home["win"],
        }
    )
    return labels.reset_index(drop=True)
