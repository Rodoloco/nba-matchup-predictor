import numpy as np
import pandas as pd

from src.modeling.dataset import (
    FEATURE_COLUMNS,
    build_model_frame,
    feature_matrix_columns,
)
from src.modeling.evaluate import evaluate_predictions, naive_home_court_accuracy
from src.modeling.split import season_start_year, time_based_split


def _matchup_features_fixture() -> pd.DataFrame:
    """One complete game (G0: team 1 home vs team 2 away), fully populated
    features, plus one incomplete game (G1) missing the away side entirely
    to exercise the NaN-drop path."""
    common = {c: 1.0 for c in FEATURE_COLUMNS}
    common["is_back_to_back"] = False
    rows = [
        {"game_id": "G0", "team_id": 1, "game_date": pd.Timestamp("2023-11-01"),
         "is_home": True, **common},
        {"game_id": "G0", "team_id": 2, "game_date": pd.Timestamp("2023-11-01"),
         "is_home": False, **common, "elo_rating": 1450.0},
        {"game_id": "G1", "team_id": 1, "game_date": pd.Timestamp("2023-11-03"),
         "is_home": True, **common, "rolling_ppg_5": np.nan},
    ]
    return pd.DataFrame(rows)


def _matchup_labels_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"game_id": "G0", "home_team_id": 1, "away_team_id": 2, "home_win": True},
            {"game_id": "G1", "home_team_id": 1, "away_team_id": 3, "home_win": False},
        ]
    )


def test_build_model_frame_joins_home_and_away_and_computes_elo_diff():
    frame = build_model_frame(_matchup_features_fixture(), _matchup_labels_fixture())
    assert len(frame) == 1  # G1 dropped: no away-side feature row, then NaN drop
    row = frame.iloc[0]
    assert row["game_id"] == "G0"
    assert row["home_elo_rating"] == 1.0
    assert row["away_elo_rating"] == 1450.0
    assert row["elo_diff"] == 1.0 - 1450.0
    assert bool(row["home_win"]) is True


def test_feature_matrix_columns_cover_both_sides_plus_elo_diff():
    cols = feature_matrix_columns()
    assert "elo_diff" in cols
    assert f"home_{FEATURE_COLUMNS[0]}" in cols
    assert f"away_{FEATURE_COLUMNS[0]}" in cols


def test_season_start_year_handles_calendar_rollover():
    dates = pd.to_datetime(["2023-10-25", "2024-01-15", "2024-06-01", "2024-11-01"])
    years = season_start_year(dates)
    assert list(years) == [2023, 2023, 2023, 2024]


def test_time_based_split_keeps_train_strictly_before_test_season():
    df = pd.DataFrame(
        {
            "game_date": pd.to_datetime(
                [
                    "2021-11-01", "2022-11-01", "2023-11-01",  # N-3..N-1
                    "2024-11-01", "2025-03-01",  # test season, early/late half
                ]
            )
        }
    )
    train, val, test = time_based_split(df, test_season_start_year=2024)
    assert len(train) == 3
    assert len(val) + len(test) == 2
    assert val.iloc[0]["game_date"] < test.iloc[0]["game_date"]


def test_naive_home_court_accuracy():
    y = pd.Series([True, True, True, False])
    assert naive_home_court_accuracy(y) == 0.75


def test_evaluate_predictions_reports_accuracy_logloss_and_baseline():
    y_true = pd.Series([1, 1, 0, 1])
    y_prob = np.array([0.9, 0.8, 0.2, 0.6])
    metrics = evaluate_predictions(y_true, y_prob)
    assert metrics["accuracy"] == 1.0
    assert metrics["naive_home_court_accuracy"] == 0.75
    assert metrics["log_loss"] > 0
