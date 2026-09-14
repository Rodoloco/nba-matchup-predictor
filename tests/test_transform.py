import pandas as pd

from src.transform.clean import (
    _parse_matchup,
    _season_from_season_id,
    clean_player_game_logs,
    clean_rosters,
    clean_team_game_logs,
    clean_teams,
    clean_upcoming_games,
)


def _teams_fixture():
    return pd.DataFrame(
        [
            {"id": 1610612759, "abbreviation": "SAS", "full_name": "San Antonio Spurs"},
            {"id": 1610612747, "abbreviation": "LAL", "full_name": "Los Angeles Lakers"},
        ]
    )


def test_parse_matchup_home():
    is_home, opp = _parse_matchup("SAS vs. LAL")
    assert is_home == True
    assert opp == "LAL"


def test_parse_matchup_away():
    is_home, opp = _parse_matchup("SAS @ LAL")
    assert is_home == False
    assert opp == "LAL"


def test_season_from_season_id():
    assert _season_from_season_id("22023") == "2023-24"
    assert _season_from_season_id(22025) == "2025-26"


def test_clean_teams_adds_conference_division_and_dedupes():
    raw = pd.concat([_teams_fixture(), _teams_fixture()], ignore_index=True)
    out = clean_teams(raw)
    assert len(out) == 2
    sas = out[out["abbreviation"] == "SAS"].iloc[0]
    assert sas["conference"] == "West"
    assert sas["division"] == "Southwest"


def test_clean_rosters_renames_and_types():
    raw = pd.DataFrame(
        [
            {"TeamID": 1610612759, "PLAYER_ID": 101, "PLAYER": "Victor Wembanyama",
             "POSITION": "F-C"},
        ]
    )
    out = clean_rosters(raw, "2025-26")
    row = out.iloc[0]
    assert row["team_id"] == 1610612759
    assert row["player_id"] == 101
    assert row["player_name"] == "Victor Wembanyama"
    assert row["season"] == "2025-26"


def test_clean_team_game_logs_derives_home_away_and_opp_pts():
    teams = _teams_fixture()
    raw = pd.DataFrame(
        [
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612759, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "SAS vs. LAL", "WL": "W",
             "PTS": 110},
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612747, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "LAL @ SAS", "WL": "L",
             "PTS": 100},
        ]
    )
    out = clean_team_game_logs(raw, teams)
    sas_row = out[out["team_id"] == 1610612759].iloc[0]
    lal_row = out[out["team_id"] == 1610612747].iloc[0]

    assert sas_row["is_home"] == True
    assert sas_row["opponent_id"] == 1610612747
    assert sas_row["opp_pts"] == 100
    assert sas_row["win"] == True

    assert lal_row["is_home"] == False
    assert lal_row["opp_pts"] == 110
    assert lal_row["win"] == False


def test_clean_team_game_logs_dedupes_on_game_and_team_keeping_latest_ingest():
    teams = _teams_fixture()
    raw = pd.DataFrame(
        [
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612759, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "SAS vs. LAL", "WL": "L",
             "PTS": 90, "_ingest_date": "2023-10-25"},
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612747, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "LAL @ SAS", "WL": "W",
             "PTS": 95, "_ingest_date": "2023-10-25"},
            # corrected box score landed a day later
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612759, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "SAS vs. LAL", "WL": "W",
             "PTS": 110, "_ingest_date": "2023-10-26"},
            {"GAME_ID": "0022300001", "TEAM_ID": 1610612747, "SEASON_ID": "22023",
             "GAME_DATE": "2023-10-25", "MATCHUP": "LAL @ SAS", "WL": "L",
             "PTS": 100, "_ingest_date": "2023-10-26"},
        ]
    )
    out = clean_team_game_logs(raw, teams)
    assert len(out) == 2
    sas_row = out[out["team_id"] == 1610612759].iloc[0]
    assert sas_row["pts"] == 110
    assert sas_row["win"] == True


def test_clean_player_game_logs_types_and_dedupes():
    raw = pd.DataFrame(
        [
            {"GAME_ID": "0022300001", "PLAYER_ID": 101, "TEAM_ID": 1610612759,
             "SEASON_ID": "22023", "GAME_DATE": "2023-10-25"},
            {"GAME_ID": "0022300001", "PLAYER_ID": 101, "TEAM_ID": 1610612759,
             "SEASON_ID": "22023", "GAME_DATE": "2023-10-25"},
        ]
    )
    out = clean_player_game_logs(raw)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["player_id"] == 101
    assert row["team_id"] == 1610612759
    assert row["season"] == "2023-24"


def test_clean_upcoming_games_renames_and_dedupes_on_reschedule():
    raw = pd.DataFrame(
        [
            {"GAME_ID": "0022400500", "GAME_DATE_EST": "2024-01-07",
             "HOME_TEAM_ID": 1610612759, "VISITOR_TEAM_ID": 1610612747,
             "_ingest_date": "2024-01-01"},
            # rescheduled to a later date, re-fetched the next day
            {"GAME_ID": "0022400500", "GAME_DATE_EST": "2024-01-09",
             "HOME_TEAM_ID": 1610612759, "VISITOR_TEAM_ID": 1610612747,
             "_ingest_date": "2024-01-02"},
        ]
    )
    out = clean_upcoming_games(raw)
    assert len(out) == 1
    row = out.iloc[0]
    assert str(row["game_date"]) == "2024-01-09"
    assert row["home_team_id"] == 1610612759
    assert row["away_team_id"] == 1610612747
