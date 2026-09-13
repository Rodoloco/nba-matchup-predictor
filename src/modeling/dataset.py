"""gold.matchup_features + gold.matchup_labels -> one row per game,
model-ready. Pure pandas, no MLflow/sklearn here, so it's testable
without a live cluster or trained model.

matchup_features is one row per (game_id, team_id) -- Phase 3's grain,
chosen so features stay leakage-safe per-team. Modeling needs one row
per game, so this pairs each game's home-side and away-side feature
rows into home_*/away_* columns.
"""

import pandas as pd

FEATURE_COLUMNS = [
    "rolling_ppg_5", "rolling_ppg_10", "rolling_oppg_5", "rolling_oppg_10",
    "rolling_net_rating_10", "win_pct_season_to_date", "win_streak",
    "rest_days", "is_back_to_back", "h2h_win_pct_last_3yr", "elo_rating",
]


def build_model_frame(
    matchup_features: pd.DataFrame, matchup_labels: pd.DataFrame
) -> pd.DataFrame:
    """One row per game_id: home_<feature>/away_<feature> columns, elo_diff,
    game_date (carried through for the time-based split), and the home_win
    label. Rows with missing home or away features (e.g. a team's first
    game with no rolling history) are dropped -- the model can't use NaNs."""
    home_features = matchup_features[matchup_features["is_home"]].add_prefix("home_")
    away_features = matchup_features[~matchup_features["is_home"]].add_prefix("away_")

    merged = home_features.merge(
        away_features,
        left_on="home_game_id",
        right_on="away_game_id",
        how="inner",
    ).rename(columns={"home_game_id": "game_id"})

    merged = merged.merge(matchup_labels, on="game_id", how="inner")
    merged["game_date"] = merged["home_game_date"]
    merged["elo_diff"] = merged["home_elo_rating"] - merged["away_elo_rating"]

    model_cols = (
        ["game_id", "game_date"]
        + [f"home_{c}" for c in FEATURE_COLUMNS]
        + [f"away_{c}" for c in FEATURE_COLUMNS]
        + ["elo_diff", "home_win"]
    )
    frame = merged[model_cols].dropna(
        subset=[f"home_{c}" for c in FEATURE_COLUMNS]
        + [f"away_{c}" for c in FEATURE_COLUMNS]
    )
    return frame.reset_index(drop=True)


def feature_matrix_columns() -> list[str]:
    return (
        [f"home_{c}" for c in FEATURE_COLUMNS]
        + [f"away_{c}" for c in FEATURE_COLUMNS]
        + ["elo_diff"]
    )
