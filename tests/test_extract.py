"""The schedule download, with both NBA endpoints faked."""

from datetime import date, timedelta

import pandas as pd
import pytest

from src.ingestion import extract
from src.transform.clean import clean_upcoming_games

START = date(2026, 12, 26)
DAYS = [(START + timedelta(days=n)).isoformat() for n in range(7)]
HOME, AWAY = 1610612764, 1610612759


def scoreboard(day, games=1):
    """The parts of a real scoreboardv3 response that we read."""
    game = {
        "gameId": f"G{day}", "gameStatus": 1, "gameStatusText": "5:00 pm ET ",
        "homeTeam": {"teamId": HOME}, "awayTeam": {"teamId": AWAY},
    }
    return {"scoreboard": {"gameDate": day, "games": [game] * games}}


def season_schedule():
    return pd.DataFrame({
        "gameId": [f"G{d}" for d in DAYS],
        "gameDate": [pd.Timestamp(d).strftime("%m/%d/%Y 00:00:00") for d in DAYS],
        "homeTeam_teamId": HOME, "awayTeam_teamId": AWAY, "gameStatus": 1,
        "gameStatusText": "5:00 pm ET", "arenaName": "Capital One Arena",
    })


@pytest.fixture
def nba(monkeypatch):
    """Set `down` to days that fail, `recovers_after` to rounds until they work."""

    class Api:
        down, season_down, recovers_after = set(), False, None
        no_games, waits, seasons = set(), [], []

    api = Api()
    api.waits, api.seasons = [], []

    def failing():
        return api.recovers_after is None or len(api.waits) < api.recovers_after

    class Scoreboard:
        def __init__(self, game_date):
            self.day = game_date

        def get_dict(self):
            if self.day in api.down and failing():
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return scoreboard(self.day, games=self.day not in api.no_games)

    class Season:
        def __init__(self, season):
            api.seasons.append(season)

        def get_data_frames(self):
            if api.season_down:
                raise TimeoutError("timed out")
            return [season_schedule()]

    monkeypatch.setattr(extract.scoreboardv3, "ScoreboardV3", Scoreboard)
    monkeypatch.setattr(extract.scheduleleaguev2, "ScheduleLeagueV2", Season)
    monkeypatch.setattr(extract, "throttle", lambda: None)
    api.run = lambda: extract.extract_upcoming_games(7, START, sleep_fn=api.waits.append)
    return api


def test_maps_v3_to_the_schedule_columns_and_adds_arenas(nba):
    games = nba.run()
    assert list(games.columns) == extract.SCHEDULE_COLUMNS
    assert games.iloc[0].to_dict() == {
        "GAME_ID": "G2026-12-26", "GAME_DATE_EST": "2026-12-26T00:00:00",
        "HOME_TEAM_ID": HOME, "VISITOR_TEAM_ID": AWAY, "GAME_STATUS_ID": 1,
        "GAME_STATUS_TEXT": "5:00 pm ET", "ARENA_NAME": "Capital One Arena",
    }
    assert nba.seasons == ["2026-27"] and nba.waits == []
    clean = clean_upcoming_games(games)
    assert list(clean["game_date"].astype(str)) == DAYS


def test_season_schedule_covers_failed_days_without_waiting(nba, capsys):
    expected = nba.run()
    nba.down = {DAYS[0], DAYS[6]}
    pd.testing.assert_frame_equal(nba.run(), expected)
    assert nba.waits == []
    assert capsys.readouterr().out.count("Used the season schedule") == 2


def test_waits_and_recovers_when_both_sources_fail(nba):
    nba.down, nba.season_down, nba.recovers_after = {DAYS[6]}, True, 3
    games = nba.run()
    assert list(games["GAME_ID"]) == [f"G{d}" for d in DAYS]
    assert nba.waits == [15, 30, 60]
    assert games["ARENA_NAME"].isna().all()  # no arenas, but still usable


def test_missing_later_day_is_skipped_with_a_warning(nba, capsys):
    nba.down, nba.season_down = {DAYS[6]}, True
    assert list(nba.run()["GAME_ID"]) == [f"G{d}" for d in DAYS[:6]]
    assert sum(nba.waits) == 465
    assert f"scoreboard failed for {DAYS[6]}" in capsys.readouterr().out


def test_missing_today_is_an_error(nba):
    nba.down, nba.season_down = {DAYS[0]}, True
    with pytest.raises(RuntimeError, match=DAYS[0]):
        nba.run()


def test_a_day_without_games_is_not_a_failure(nba):
    nba.no_games = {DAYS[0]}
    assert len(nba.run()) == 6
    assert nba.waits == []
    nba.no_games = set(DAYS)
    games = nba.run()
    assert games.empty and list(games.columns) == extract.SCHEDULE_COLUMNS


def test_rejects_a_response_for_another_day(nba, monkeypatch):
    monkeypatch.setattr(
        extract.scoreboardv3.ScoreboardV3, "get_dict", lambda self: scoreboard("2020-01-01")
    )
    with pytest.raises(ValueError, match="asked for 2026-12-26"):
        extract._fetch_scoreboard(DAYS[0])
