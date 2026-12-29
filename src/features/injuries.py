"""Injury report + box scores -> how much of each team is missing.

Two numbers per team and game, for minutes and again for points:
    out_*      share of the team's usual total that is listed as out
    new_out_*  the same, minus its average over the team's last 10 games.
               Long absences already show in recent form and Elo.

"Usual" is each player's average over their last 10 games for the team. Games
are walked in date order and a game is only added to a player's history after
its own row is built, so nothing here looks ahead.
"""

import unicodedata

import numpy as np
import pandas as pd

# How likely each status is to mean the player sits. Rough, fixed values.
CHANCE_OUT = {
    "Out": 1.0, "Doubtful": 0.75, "Questionable": 0.5, "Probable": 0.1, "Available": 0.0,
}
RECENT_GAMES = 10
ROTATION = 10  # players whose averages add up to the team's usual total
FORGET_AFTER = 60  # team games without playing before a player stops counting
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
INJURY_COLUMNS = ["out_min", "out_pts", "new_out_min", "new_out_pts"]


def player_key(name: str) -> str:
    """Names differ between sources in accents, punctuation and suffixes."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = ["".join(c for c in word if c.isalnum()) for word in plain.split()]
    words = [w for w in words if w]
    if len(words) > 2 and words[-1] in SUFFIXES:
        words.pop()
    return "".join(words)


def build_injury_features(
    team_games: pd.DataFrame, player_box: pd.DataFrame, injuries: pd.DataFrame
) -> pd.DataFrame:
    """One row per (game_id, team_id) in team_games, which may include games
    not yet played. Games on dates without a report are left out: no report is
    not the same as nobody injured.

    team_games: game_id, team_id, game_date, season
    player_box: game_id, team_id, player_name, min, pts
    injuries:   game_date, team_id, player_name, status"""
    chance_out = {
        (row.game_date, row.team_id, player_key(row.player_name)): CHANCE_OUT[row.status]
        for row in injuries.itertuples()
    }
    report_dates = set(injuries["game_date"])
    box = player_box[player_box["min"].fillna(0) > 0]
    keys = box["player_name"].map({n: player_key(n) for n in box["player_name"].unique()})
    played: dict[tuple, dict[str, tuple]] = {}
    for game_id, team_id, key, minutes, points in zip(
        box["game_id"], box["team_id"], keys, box["min"], box["pts"], strict=True
    ):
        played.setdefault((game_id, team_id), {})[key] = (float(minutes), float(points))

    history: dict[tuple, list[tuple]] = {}  # (team, player) -> each game's minutes and points
    roster: dict[int, set[str]] = {}
    last_played: dict[tuple, int] = {}  # (team, player) -> the team's game number
    current_team: dict[str, int] = {}
    games_so_far: dict[int, int] = {}
    earlier: dict[tuple, list] = {}  # (team, season) -> earlier shares

    rows = []
    for game in team_games.sort_values(["game_date", "game_id"]).itertuples():
        team = game.team_id
        number = games_so_far[team] = games_so_far.get(team, 0) + 1
        usual = {
            key: np.mean(history[team, key][-RECENT_GAMES:], axis=0)
            for key in roster.get(team, ())
            if current_team[key] == team and number - last_played[team, key] <= FORGET_AFTER
        }
        if game.game_date in report_dates and usual:
            averages = np.array(list(usual.values()))
            total = np.sort(averages, axis=0)[-ROTATION:].sum(axis=0)
            chances = np.array([chance_out.get((game.game_date, team, k), 0.0) for k in usual])
            share = chances @ averages / np.maximum(total, 1.0)
            before = earlier.setdefault((team, game.season), [])
            usual_share = np.mean(before[-RECENT_GAMES:], axis=0) if before else np.zeros(2)
            rows.append([game.game_id, team, *share, *(share - usual_share)])
            before.append(share)

        for key, line in played.get((game.game_id, team), {}).items():
            history.setdefault((team, key), []).append(line)
            roster.setdefault(team, set()).add(key)
            last_played[team, key] = number
            current_team[key] = team
    return pd.DataFrame(rows, columns=["game_id", "team_id", *INJURY_COLUMNS])


def add_to_games(games: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Add home_* and away_* injury columns. Games missing either side are dropped."""
    for side in ("home", "away"):
        renamed = features.rename(columns={c: f"{side}_{c}" for c in ["team_id", *INJURY_COLUMNS]})
        games = games.merge(renamed, on=["game_id", f"{side}_team_id"], how="inner")
    return games
