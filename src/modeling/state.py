"""Current per-team form, as of the most recent completed game --
the "entering the next game" features an already-played game's rolling
stats represent, but computed for a game that *hasn't* happened yet.

silver.team_game_logs only has completed games, so gold.matchup_features
(Phase 3) can't cover upcoming games: there's no pts/opp_pts/win row to
attach features to. This module derives the same feature set directly
from team history instead, for use by src/modeling/score.py (Phase 6).
"""

import numpy as np
import pandas as pd

from src.features.engineer import compute_current_streak, compute_final_elo_ratings

H2H_TRAILING_SEASONS = 3


def current_team_form(team_game_logs: pd.DataFrame) -> pd.DataFrame:
    """One row per team_id: rolling stats/win-pct/streak/last_game_date/
    current_season as of right now (i.e. inclusive of each team's most
    recent completed game, not shifted -- that game has already happened,
    so it belongs in the window for the team's *next* game)."""
    rows = []
    for team_id, group in team_game_logs.groupby("team_id"):
        group = group.sort_values("game_date")
        current_season = group["season"].iloc[-1]
        season_games = group[group["season"] == current_season]

        rows.append(
            {
                "team_id": team_id,
                "last_game_date": group["game_date"].iloc[-1],
                "current_season": current_season,
                "rolling_ppg_5": group["pts"].tail(5).mean(),
                "rolling_ppg_10": group["pts"].tail(10).mean(),
                "rolling_oppg_5": group["opp_pts"].tail(5).mean(),
                "rolling_oppg_10": group["opp_pts"].tail(10).mean(),
                "rolling_net_rating_10": (
                    group["pts"].tail(10) - group["opp_pts"].tail(10)
                ).mean(),
                "win_pct_season_to_date": season_games["win"].mean(),
                "win_streak": compute_current_streak(group["win"]),
            }
        )
    return pd.DataFrame(rows).set_index("team_id")


def h2h_win_pct_as_of_now(
    team_game_logs: pd.DataFrame, team_id: int, opponent_id: int, current_season: str
) -> float:
    """Win % vs. this specific opponent across the trailing H2H_TRAILING_SEASONS
    seasons (current season and the two before it), using all games played
    so far -- there's no "before this game" cutoff since the game hasn't
    happened yet."""
    current_start_year = int(str(current_season)[:4])
    matchups = team_game_logs[
        (team_game_logs["team_id"] == team_id)
        & (team_game_logs["opponent_id"] == opponent_id)
        & (
            team_game_logs["season"].str.slice(0, 4).astype(int)
            >= current_start_year - (H2H_TRAILING_SEASONS - 1)
        )
    ]
    return matchups["win"].mean() if len(matchups) else np.nan


def _previous_game_date(schedule: pd.DataFrame, team_id: int, game_date, last_played):
    """The team's latest game before game_date, counting scheduled games as
    well as played ones: a game five days out usually has others before it."""
    is_team = (schedule["home_team_id"] == team_id) | (schedule["away_team_id"] == team_id)
    earlier = schedule.loc[is_team & (schedule["game_date"] < game_date), "game_date"]
    return max([last_played, *earlier])


def build_scoring_frame(
    upcoming_games: pd.DataFrame, team_game_logs: pd.DataFrame
) -> pd.DataFrame:
    """One row per upcoming game_id, feature columns matching
    src/modeling/dataset.py's feature_matrix_columns() -- ready to hand
    to a trained model's predict_proba. Games for a team with no prior
    history in team_game_logs (can't happen in-season, but guards a cold
    start) are dropped, same NaN-safety rule as build_model_frame."""
    form = current_team_form(team_game_logs)
    elo = compute_final_elo_ratings(team_game_logs)

    rows = []
    for game in upcoming_games.itertuples():
        if game.home_team_id not in form.index or game.away_team_id not in form.index:
            continue
        home = form.loc[game.home_team_id]
        away = form.loc[game.away_team_id]

        home_rest = (
            game.game_date
            - _previous_game_date(
                upcoming_games, game.home_team_id, game.game_date, home["last_game_date"]
            )
        ).days
        away_rest = (
            game.game_date
            - _previous_game_date(
                upcoming_games, game.away_team_id, game.game_date, away["last_game_date"]
            )
        ).days

        row = {
            "game_id": game.game_id,
            "game_date": game.game_date,
            "home_team_id": game.home_team_id,
            "away_team_id": game.away_team_id,
            "home_rolling_ppg_5": home["rolling_ppg_5"],
            "home_rolling_ppg_10": home["rolling_ppg_10"],
            "home_rolling_oppg_5": home["rolling_oppg_5"],
            "home_rolling_oppg_10": home["rolling_oppg_10"],
            "home_rolling_net_rating_10": home["rolling_net_rating_10"],
            "home_win_pct_season_to_date": home["win_pct_season_to_date"],
            "home_win_streak": home["win_streak"],
            "home_rest_days": home_rest,
            "home_is_back_to_back": home_rest == 1,
            "home_h2h_win_pct_last_3yr": h2h_win_pct_as_of_now(
                team_game_logs, game.home_team_id, game.away_team_id, home["current_season"]
            ),
            "home_elo_rating": elo.get(game.home_team_id, 1500.0),
            "away_rolling_ppg_5": away["rolling_ppg_5"],
            "away_rolling_ppg_10": away["rolling_ppg_10"],
            "away_rolling_oppg_5": away["rolling_oppg_5"],
            "away_rolling_oppg_10": away["rolling_oppg_10"],
            "away_rolling_net_rating_10": away["rolling_net_rating_10"],
            "away_win_pct_season_to_date": away["win_pct_season_to_date"],
            "away_win_streak": away["win_streak"],
            "away_rest_days": away_rest,
            "away_is_back_to_back": away_rest == 1,
            "away_h2h_win_pct_last_3yr": h2h_win_pct_as_of_now(
                team_game_logs, game.away_team_id, game.home_team_id, away["current_season"]
            ),
            "away_elo_rating": elo.get(game.away_team_id, 1500.0),
        }
        row["elo_diff"] = row["home_elo_rating"] - row["away_elo_rating"]
        rows.append(row)

    return pd.DataFrame(rows)
