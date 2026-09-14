import pandas as pd

from src.modeling.state import (
    build_scoring_frame,
    current_team_form,
    h2h_win_pct_as_of_now,
)


def _team_game_logs_fixture() -> pd.DataFrame:
    """Team 1 and team 2 have played each other twice this season; team 1
    won both. Team 1's last game was 2024-01-05, team 2's was 2024-01-06 --
    an upcoming game on 2024-01-07 is a back-to-back for team 2 only."""
    rows = [
        {"game_id": "G0", "team_id": 1, "opponent_id": 2, "game_date": pd.Timestamp("2023-12-01"),
         "is_home": True, "pts": 100, "opp_pts": 90, "win": True, "season": "2023-24"},
        {"game_id": "G0", "team_id": 2, "opponent_id": 1, "game_date": pd.Timestamp("2023-12-01"),
         "is_home": False, "pts": 90, "opp_pts": 100, "win": False, "season": "2023-24"},
        {"game_id": "G1", "team_id": 1, "opponent_id": 2, "game_date": pd.Timestamp("2024-01-05"),
         "is_home": True, "pts": 110, "opp_pts": 95, "win": True, "season": "2023-24"},
        {"game_id": "G1", "team_id": 2, "opponent_id": 1, "game_date": pd.Timestamp("2024-01-05"),
         "is_home": False, "pts": 95, "opp_pts": 110, "win": False, "season": "2023-24"},
        {"game_id": "G2", "team_id": 2, "opponent_id": 3, "game_date": pd.Timestamp("2024-01-06"),
         "is_home": True, "pts": 105, "opp_pts": 100, "win": True, "season": "2023-24"},
        {"game_id": "G2", "team_id": 3, "opponent_id": 2, "game_date": pd.Timestamp("2024-01-06"),
         "is_home": False, "pts": 100, "opp_pts": 105, "win": False, "season": "2023-24"},
    ]
    return pd.DataFrame(rows)


def test_current_team_form_uses_most_recent_game_inclusive():
    form = current_team_form(_team_game_logs_fixture())
    team1 = form.loc[1]
    assert team1["rolling_ppg_5"] == (100 + 110) / 2  # both games included, not shifted
    assert team1["last_game_date"] == pd.Timestamp("2024-01-05")
    assert team1["win_streak"] == 2  # won both games played so far


def test_h2h_win_pct_as_of_now_uses_all_history_no_date_cutoff():
    df = _team_game_logs_fixture()
    pct = h2h_win_pct_as_of_now(df, team_id=1, opponent_id=2, current_season="2023-24")
    assert pct == 1.0  # won both head-to-head meetings


def test_build_scoring_frame_computes_rest_days_and_back_to_back():
    df = _team_game_logs_fixture()
    upcoming = pd.DataFrame(
        [{"game_id": "G3", "game_date": pd.Timestamp("2024-01-07"),
          "home_team_id": 1, "away_team_id": 2}]
    )
    frame = build_scoring_frame(upcoming, df)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["home_rest_days"] == 2  # team 1 last played 2024-01-05
    assert row["away_rest_days"] == 1  # team 2 last played 2024-01-06
    assert bool(row["home_is_back_to_back"]) is False
    assert bool(row["away_is_back_to_back"]) is True
    assert row["home_h2h_win_pct_last_3yr"] == 1.0


def test_build_scoring_frame_drops_games_for_teams_with_no_history():
    df = _team_game_logs_fixture()
    upcoming = pd.DataFrame(
        [{"game_id": "G4", "game_date": pd.Timestamp("2024-01-07"),
          "home_team_id": 1, "away_team_id": 999}]
    )
    frame = build_scoring_frame(upcoming, df)
    assert len(frame) == 0
