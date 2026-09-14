"""nba_api extraction -> bronze DataFrames, all 30 teams.

Each function returns a pandas DataFrame matching one nba_api endpoint's
raw response shape (minus the rate-limiting/retry plumbing), landed
append-only by run_ingest.py. No transformation happens here -- that's
src/transform/'s job. Keeping extraction free of business logic means
a bad transform can be fixed and replayed against bronze without
re-hitting the API.
"""

from datetime import date, timedelta

import pandas as pd
from nba_api.stats.endpoints import (
    commonteamroster,
    leaguegamelog,
    scoreboardv2,
)
from nba_api.stats.static import teams as static_teams

from src.ingestion.rate_limit import with_retry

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


@with_retry
def _fetch_scoreboard(game_date: str) -> pd.DataFrame:
    return scoreboardv2.ScoreboardV2(game_date=game_date).game_header.get_data_frame()


def extract_upcoming_games(days_ahead: int = 7, start_date: date | None = None) -> pd.DataFrame:
    """Scheduled games for the next `days_ahead` calendar days, one row per
    game with GAME_ID/GAME_DATE_EST/HOME_TEAM_ID/VISITOR_TEAM_ID -- one
    scoreboard call per day, since scoreboardv2 is single-date, league-wide.
    Feeds the batch inference job (Phase 6): these games haven't been
    played, so they can't come from leaguegamelog."""
    start_date = start_date or date.today()
    frames = []
    for offset in range(days_ahead):
        day = start_date + timedelta(days=offset)
        frames.append(_fetch_scoreboard(day.strftime("%Y-%m-%d")))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
