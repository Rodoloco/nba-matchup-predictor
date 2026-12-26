"""nba_api extraction -> bronze DataFrames, all 30 teams.

Each function returns a pandas DataFrame matching one nba_api endpoint's
raw response shape (minus the rate-limiting/retry plumbing), landed
append-only by run_ingest.py. No transformation happens here -- that's
src/transform/'s job. Keeping extraction free of business logic means
a bad transform can be fixed and replayed against bronze without
re-hitting the API.
"""

import time
from datetime import date, timedelta

import pandas as pd
from nba_api.stats.endpoints import (
    commonteamroster,
    leaguegamelog,
    scheduleleaguev2,
    scoreboardv3,
)
from nba_api.stats.static import teams as static_teams

from src.ingestion.rate_limit import throttle, with_retry
from src.pipeline.seasons import current_season_start_year

ALL_TEAMS = static_teams.get_teams()  # 30 teams, static data, no API call


def get_all_team_ids() -> list[int]:
    return [t["id"] for t in ALL_TEAMS]


def extract_teams() -> pd.DataFrame:
    """Static team reference data (id, abbreviation, full_name, conference, division)."""
    return pd.DataFrame(ALL_TEAMS)


@with_retry
def _fetch_roster(team_id: int, season: str) -> pd.DataFrame:
    return commonteamroster.CommonTeamRoster(
        team_id=team_id, season=season
    ).get_data_frames()[0]


def extract_rosters(season: str, team_ids: list[int] | None = None) -> pd.DataFrame:
    """One row per player per team for the given season, all teams by default."""
    team_ids = team_ids or get_all_team_ids()
    frames = [_fetch_roster(team_id, season) for team_id in team_ids]
    return pd.concat(frames, ignore_index=True)


@with_retry
def _fetch_league_game_log(season: str, season_type: str) -> pd.DataFrame:
    return leaguegamelog.LeagueGameLog(
        season=season, season_type_all_star=season_type
    ).get_data_frames()[0]


def extract_team_game_logs(
    season: str, season_type: str = "Regular Season"
) -> pd.DataFrame:
    """One row per team per game for the season -- a single league-wide call,
    not 30 per-team calls (leaguegamelog already returns every team)."""
    return _fetch_league_game_log(season, season_type)


@with_retry
def _fetch_player_league_game_log(season: str, season_type: str) -> pd.DataFrame:
    return leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation="P",
    ).get_data_frames()[0]


def extract_player_game_logs(
    season: str, season_type: str = "Regular Season"
) -> pd.DataFrame:
    """One row per player per game for the season -- also a single league-wide
    call via leaguegamelog's player mode, not a per-team/per-player loop."""
    return _fetch_player_league_game_log(season, season_type)


SCHEDULE_COLUMNS = [
    "GAME_ID", "GAME_DATE_EST", "HOME_TEAM_ID", "VISITOR_TEAM_ID",
    "GAME_STATUS_ID", "GAME_STATUS_TEXT", "ARENA_NAME",
]
# Seconds to wait before each round. NBA outages often last minutes, and the
# wait is shared by every missing day, so it adds up to about 8 minutes at most.
SCHEDULE_WAITS = (0, 15, 30, 60, 120, 240)


def _fetch_scoreboard(day: str) -> pd.DataFrame:
    """One day's games. scoreboardv3 has no arena, so that stays empty here."""
    throttle()
    board = scoreboardv3.ScoreboardV3(game_date=day).get_dict()["scoreboard"]
    if board["gameDate"] != day:
        raise ValueError(f"asked for {day}, got {board['gameDate']}")
    rows = [
        {
            "GAME_ID": game["gameId"],
            "GAME_DATE_EST": f"{day}T00:00:00",
            "HOME_TEAM_ID": game["homeTeam"]["teamId"],
            "VISITOR_TEAM_ID": game["awayTeam"]["teamId"],
            "GAME_STATUS_ID": game["gameStatus"],
            "GAME_STATUS_TEXT": game["gameStatusText"].strip(),
            "ARENA_NAME": None,
        }
        for game in board["games"]
    ]
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def _fetch_season_schedule(season: str) -> pd.DataFrame:
    """Every game of the season in one call, arenas included."""
    throttle()
    raw = scheduleleaguev2.ScheduleLeagueV2(season=season).get_data_frames()[0]
    if raw.empty:
        raise ValueError(f"no games in the {season} schedule")
    days = pd.to_datetime(raw["gameDate"]).dt.strftime("%Y-%m-%dT00:00:00")
    return pd.DataFrame(
        {
            "GAME_ID": raw["gameId"],
            "GAME_DATE_EST": days,
            "HOME_TEAM_ID": raw["homeTeam_teamId"],
            "VISITOR_TEAM_ID": raw["awayTeam_teamId"],
            "GAME_STATUS_ID": raw["gameStatus"],
            "GAME_STATUS_TEXT": raw["gameStatusText"].str.strip(),
            "ARENA_NAME": raw["arenaName"],
        }
    )[SCHEDULE_COLUMNS]


def extract_upcoming_games(
    days_ahead: int = 7, start_date: date | None = None, sleep_fn=time.sleep
) -> pd.DataFrame:
    """Scheduled games for the next `days_ahead` days, one row per game.

    Each day comes from scoreboardv3. The season schedule adds arenas and
    covers any day the scoreboard couldn't return. Only when a day is missing
    from both does this wait and try again. After that, a missing later day is
    skipped with a warning (tomorrow's run will ask for it again), but a
    missing first day is an error: those games would never be predicted."""
    start_date = start_date or date.today()
    days = [(start_date + timedelta(days=n)).isoformat() for n in range(days_ahead)]
    start_year = current_season_start_year(start_date)
    season_name = f"{start_year}-{(start_year + 1) % 100:02d}"
    found: dict[str, pd.DataFrame] = {}
    season, errors = None, {}

    for wait in SCHEDULE_WAITS:
        if wait:
            print(f"Schedule: retrying in {wait}s, missing {', '.join(errors)}")
            sleep_fn(wait)
        for day in [d for d in days if d not in found]:
            try:
                found[day] = _fetch_scoreboard(day)
                errors.pop(day, None)
            except Exception as exc:  # nba_api raises plain requests and JSON errors
                errors[day] = exc
        if season is None:
            try:
                season = _fetch_season_schedule(season_name)
            except Exception as exc:
                print(f"WARNING: season schedule failed: {type(exc).__name__}: {exc}")
        if season is not None or not errors:
            break

    for day, exc in errors.items():
        reason = f"scoreboard failed for {day}: {type(exc).__name__}: {exc}"
        if season is not None:
            print(f"WARNING: {reason}. Used the season schedule instead")
            found[day] = season[season["GAME_DATE_EST"] == f"{day}T00:00:00"]
        elif day == days[0]:
            raise RuntimeError(f"No schedule for {day}, the first day needed") from exc
        else:
            print(f"WARNING: {reason}. Continuing without that day")

    games = pd.concat([found[d] for d in days if d in found], ignore_index=True)
    if season is not None:
        arenas = season.drop_duplicates("GAME_ID").set_index("GAME_ID")["ARENA_NAME"]
        games["ARENA_NAME"] = games["GAME_ID"].map(arenas)
    return games
