"""bronze -> silver transforms: pure pandas functions, no Spark/Delta I/O.

Kept free of Spark so these run in plain pytest against small fixture
DataFrames (see tests/test_transform.py), not just on a live cluster.
build_silver.py is the thin Databricks entrypoint that wraps these with
spark.table(...)/toPandas()/write.

Ports pipeline/transform.py + pipeline/load.py's design from GoSpursGo:
snake_case columns, typed dates, natural-key dedupe, derived home/away/
opponent fields -- generalized here to all 30 teams instead of one.
"""

import pandas as pd

# Static, stable for the current league alignment -- nba_api's static
# teams endpoint doesn't include conference/division, so this fills the
# gap rather than requiring an extra API call per team.
_CONFERENCE_DIVISION = {
    "ATL": ("East", "Southeast"), "BOS": ("East", "Atlantic"),
    "BKN": ("East", "Atlantic"), "CHA": ("East", "Southeast"),
    "CHI": ("East", "Central"), "CLE": ("East", "Central"),
    "DAL": ("West", "Southwest"), "DEN": ("West", "Northwest"),
    "DET": ("East", "Central"), "GSW": ("West", "Pacific"),
    "HOU": ("West", "Southwest"), "IND": ("East", "Central"),
    "LAC": ("West", "Pacific"), "LAL": ("West", "Pacific"),
    "MEM": ("West", "Southwest"), "MIA": ("East", "Southeast"),
    "MIL": ("East", "Central"), "MIN": ("West", "Northwest"),
    "NOP": ("West", "Southwest"), "NYK": ("East", "Atlantic"),
    "OKC": ("West", "Northwest"), "ORL": ("East", "Southeast"),
    "PHI": ("East", "Atlantic"), "PHX": ("West", "Pacific"),
    "POR": ("West", "Northwest"), "SAC": ("West", "Pacific"),
    "SAS": ("West", "Southwest"), "TOR": ("East", "Atlantic"),
    "UTA": ("West", "Northwest"), "WAS": ("East", "Southeast"),
}


def _dedupe_latest(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Keep one row per natural key, preferring the most recent _ingest_date.

    Bronze is append-only across days, so the same game can land more than
    once (e.g. a box score correction the day after). Silver should reflect
    the latest known value per key, not accumulate duplicates.
    """
    if "_ingest_date" not in df.columns:
        return df.drop_duplicates(subset=keys, keep="last")
    return (
        df.sort_values("_ingest_date")
        .drop_duplicates(subset=keys, keep="last")
        .drop(columns="_ingest_date")
    )


def _parse_matchup(matchup: str) -> tuple[bool, str]:
    """'SAS vs. LAL' -> (True, 'LAL'); 'SAS @ LAL' -> (False, 'LAL')."""
    is_home = " vs. " in matchup
    sep = " vs. " if is_home else " @ "
    opponent_abbr = matchup.split(sep)[1].strip()
    return is_home, opponent_abbr


def _season_from_season_id(season_id: str) -> str:
    """nba_api SEASON_ID '22023' -> '2023-24' (leading digit is season type)."""
    year = int(str(season_id)[1:])
    return f"{year}-{str(year + 1)[-2:]}"


def clean_teams(bronze_teams: pd.DataFrame) -> pd.DataFrame:
    df = bronze_teams.rename(columns={"full_name": "full_name"}).copy()
    df["id"] = df["id"].astype("int64")
    conf_div = df["abbreviation"].map(_CONFERENCE_DIVISION)
    df["conference"] = conf_div.map(lambda x: x[0] if isinstance(x, tuple) else None)
    df["division"] = conf_div.map(lambda x: x[1] if isinstance(x, tuple) else None)
    cols = ["id", "abbreviation", "full_name", "conference", "division"]
    if "_ingest_date" in df.columns:
        cols.append("_ingest_date")
    return _dedupe_latest(df[cols], ["id"])


def clean_rosters(bronze_rosters: pd.DataFrame, season: str) -> pd.DataFrame:
    df = bronze_rosters.rename(
        columns={
            "TeamID": "team_id",
            "PLAYER_ID": "player_id",
            "PLAYER": "player_name",
            "POSITION": "position",
        }
    ).copy()
    df["team_id"] = df["team_id"].astype("int64")
    df["player_id"] = df["player_id"].astype("int64")
    df["season"] = season
    keys = ["team_id", "season", "player_id"]
    cols = [*keys, "player_name", "position"]
    if "_ingest_date" in df.columns:
        cols.append("_ingest_date")
    return _dedupe_latest(df[cols], keys)


def clean_team_game_logs(
    bronze_team_game_logs: pd.DataFrame, teams: pd.DataFrame
) -> pd.DataFrame:
    df = bronze_team_game_logs.copy()
    # Dedupe on the raw natural key first (keeping the latest ingest) so a
    # same-day box-score correction can't produce two rows per (game, team)
    # for the opp_pts lookup below.
    if "_ingest_date" in df.columns:
        df = df.sort_values("_ingest_date").drop_duplicates(
            subset=["GAME_ID", "TEAM_ID"], keep="last"
        )
    abbr_to_id = dict(zip(teams["abbreviation"], teams["id"], strict=False))

    parsed = df["MATCHUP"].map(_parse_matchup)
    df["is_home"] = parsed.map(lambda p: p[0])
    df["opponent_id"] = parsed.map(lambda p: abbr_to_id[p[1]]).astype("int64")

    df["game_id"] = df["GAME_ID"].astype(str)
    df["team_id"] = df["TEAM_ID"].astype("int64")
    df["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    df["pts"] = df["PTS"].astype("int64")
    df["win"] = df["WL"] == "W"
    df["season"] = df["SEASON_ID"].map(_season_from_season_id)

    # opp_pts: the opponent's PTS in this same game, looked up from the
    # other side's row (leaguegamelog has one row per team per game).
    pts_by_game_team = df.set_index(["game_id", "team_id"])["pts"]
    df["opp_pts"] = df.apply(
        lambda r: pts_by_game_team.get((r["game_id"], r["opponent_id"]), None),
        axis=1,
    ).astype("Int64")

    keys = ["game_id", "team_id"]
    cols = [
        *keys, "game_date", "opponent_id", "is_home", "pts", "opp_pts",
        "win", "season",
    ]
    if "_ingest_date" in df.columns:
        cols.append("_ingest_date")
    return _dedupe_latest(df[cols], keys)


def clean_player_game_logs(bronze_player_game_logs: pd.DataFrame) -> pd.DataFrame:
    df = bronze_player_game_logs.copy()
    df["game_id"] = df["GAME_ID"].astype(str)
    df["player_id"] = df["PLAYER_ID"].astype("int64")
    df["team_id"] = df["TEAM_ID"].astype("int64")
    df["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    df["season"] = df["SEASON_ID"].map(_season_from_season_id)

    keys = ["game_id", "player_id"]
    cols = ["game_id", "player_id", "team_id", "game_date", "season"]
    if "_ingest_date" in df.columns:
        cols.append("_ingest_date")
    return _dedupe_latest(df[cols], keys)


BOX_SCORE_STATS = [
    "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "reb", "ast", "stl", "blk", "tov", "pf", "plus_minus",
]


def clean_box_scores(raw: pd.DataFrame, teams: pd.DataFrame, key: str) -> pd.DataFrame:
    """Full stat lines, one row per game per `key` (team_id or player_id).
    Percentages are left out: they can be worked out from makes and attempts,
    and can't be averaged correctly."""
    df = raw.rename(columns=str.lower)
    abbr_to_id = dict(zip(teams["abbreviation"], teams["id"], strict=True))
    matchup = df["matchup"].map(_parse_matchup)
    df["is_home"] = matchup.map(lambda m: m[0])
    df["opponent_id"] = matchup.map(lambda m: abbr_to_id[m[1]]).astype("int64")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["season"] = df["season_id"].map(_season_from_season_id)
    df["win"] = df["wl"] == "W"
    df[BOX_SCORE_STATS] = df[BOX_SCORE_STATS].astype("Int64")

    names = ["player_id", "player_name"] if key == "player_id" else []
    cols = ["game_id", *names, "team_id", "opponent_id", "season", "game_date",
            "is_home", "win", *BOX_SCORE_STATS]
    return df[cols].reset_index(drop=True)


def clean_upcoming_games(bronze_upcoming_games: pd.DataFrame) -> pd.DataFrame:
    """Scheduled-but-not-yet-played games, feeding the batch inference job
    (Phase 6). Same schedule can be re-fetched on consecutive days as the
    lookahead window slides, so dedupe on game_id keeping the latest ingest
    (a rescheduled game should reflect its newest known date/time)."""
    df = bronze_upcoming_games.copy()
    df["game_id"] = df["GAME_ID"].astype(str)
    df["game_date"] = pd.to_datetime(df["GAME_DATE_EST"]).dt.date
    df["home_team_id"] = df["HOME_TEAM_ID"].astype("int64")
    df["away_team_id"] = df["VISITOR_TEAM_ID"].astype("int64")

    keys = ["game_id"]
    cols = ["game_id", "game_date", "home_team_id", "away_team_id"]
    if "_ingest_date" in df.columns:
        cols.append("_ingest_date")
    return _dedupe_latest(df[cols], keys)
