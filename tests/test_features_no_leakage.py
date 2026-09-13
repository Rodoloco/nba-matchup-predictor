"""
Leakage guard for gold.matchup_features.

Every feature must be computable using only games strictly before the
target game's date. This test is the enforcement mechanism for the
leakage rule in PLAN.md section 3 -- it should run in CI on every PR
that touches src/features/, before any change reaches a Databricks job.
"""

import pandas as pd

from src.features.engineer import build_matchup_features, build_matchup_labels


def _team_game_logs_fixture() -> pd.DataFrame:
    """Two teams (A=1, B=2), 6 games head-to-head across two seasons,
    alternating home/away, known points so rolling stats are checkable
    by hand."""
    dates = pd.to_datetime(
        [
            "2023-10-25", "2023-10-27", "2023-10-29",
            "2023-11-01", "2023-11-03", "2024-10-25",
        ]
    )
    a_pts = [100, 110, 90, 105, 120, 95]
    b_pts = [95, 105, 100, 110, 115, 100]
    a_home = [True, False, True, False, True, True]
    seasons = ["2023-24"] * 5 + ["2024-25"]

    rows = []
    for i in range(6):
        game_id = f"G{i}"
        rows.append(
            {
                "game_id": game_id, "team_id": 1, "opponent_id": 2,
                "game_date": dates[i], "is_home": a_home[i],
                "pts": a_pts[i], "opp_pts": b_pts[i],
                "win": a_pts[i] > b_pts[i], "season": seasons[i],
            }
        )
        rows.append(
            {
                "game_id": game_id, "team_id": 2, "opponent_id": 1,
                "game_date": dates[i], "is_home": not a_home[i],
                "pts": b_pts[i], "opp_pts": a_pts[i],
                "win": b_pts[i] > a_pts[i], "season": seasons[i],
            }
        )
    return pd.DataFrame(rows)


def test_rolling_stats_exclude_current_game():
    """rolling_ppg_5 on game N must equal the mean of games N-5..N-1, not N-4..N."""
    df = _team_game_logs_fixture()
    out = build_matchup_features(df)

    team_a = out[out["team_id"] == 1].sort_values("game_date").reset_index(drop=True)
    a_pts_in_order = [100, 110, 90, 105, 120, 95]

    # 4th game (index 3): trailing 5 window has only 3 prior games (0,1,2).
    expected_4th = sum(a_pts_in_order[:3]) / 3
    assert team_a.loc[3, "rolling_ppg_5"] == expected_4th

    # 6th game (index 5, season 2): rolling_ppg_5 uses the 5 games strictly
    # before it (indices 0-4), never its own 95 points.
    expected_6th = sum(a_pts_in_order[0:5]) / 5
    assert team_a.loc[5, "rolling_ppg_5"] == expected_6th
    assert 95 not in [a_pts_in_order[j] for j in range(0, 5)]


def test_feature_date_precedes_game_date():
    """Rolling/cumulative features for game N must derive only from data
    dated strictly before that game's game_date -- checked by comparing
    against a hand-computed value using only prior rows."""
    df = _team_game_logs_fixture()
    out = build_matchup_features(df)

    team_a = out[out["team_id"] == 1].sort_values("game_date").reset_index(drop=True)
    a_win = [True, True, False, False, True, False]

    # win_pct_season_to_date on game index 2 (3rd game, same season) must
    # equal the win rate of games 0-1 only, not including game 2 itself.
    expected = sum(a_win[:2]) / 2
    assert team_a.loc[2, "win_pct_season_to_date"] == expected

    # First game of a new season resets win_pct_season_to_date (no prior
    # games *that season*), regardless of how many career games preceded it.
    assert pd.isna(team_a.loc[5, "win_pct_season_to_date"])


def test_win_streak_reflects_only_prior_games():
    df = _team_game_logs_fixture()
    out = build_matchup_features(df)
    team_a = out[out["team_id"] == 1].sort_values("game_date").reset_index(drop=True)

    # Entering game 0: no history -> 0.
    assert team_a.loc[0, "win_streak"] == 0
    # Entering game 1: 1 prior win -> +1.
    assert team_a.loc[1, "win_streak"] == 1
    # Entering game 2: 2 prior wins -> +2.
    assert team_a.loc[2, "win_streak"] == 2
    # Entering game 3: prior game (index 2) was a loss, streak resets to -1.
    assert team_a.loc[3, "win_streak"] == -1


def test_rest_days_and_back_to_back():
    df = _team_game_logs_fixture()
    out = build_matchup_features(df)
    team_a = out[out["team_id"] == 1].sort_values("game_date").reset_index(drop=True)

    # 2023-10-25 -> 2023-10-27 is 2 days rest, not a back-to-back.
    assert team_a.loc[1, "rest_days"] == 2
    assert bool(team_a.loc[1, "is_back_to_back"]) is False


def test_matchup_labels_derived_from_home_rows_only():
    df = _team_game_logs_fixture()
    labels = build_matchup_labels(df)
    assert len(labels) == 6  # one row per game, not per team-game
    g0 = labels[labels["game_id"] == "G0"].iloc[0]
    assert g0["home_team_id"] == 1  # team 1 was home in game 0
    assert g0["away_team_id"] == 2
    assert bool(g0["home_win"]) == (100 > 95)
