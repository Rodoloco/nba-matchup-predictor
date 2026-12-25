"""Build spurs.json, the one file the website reads.

The site never sees the internal tables, so they can change freely as long as
this file keeps its shape. Adding fields is safe. Renaming or removing one
means raising SCHEMA_VERSION and updating the site.
"""

import json

import pandas as pd

from src.features.engineer import compute_current_streak, compute_elo_ratings
from src.modeling.evaluate import evaluate_predictions
from src.modeling.state import build_scoring_frame
from src.pipeline.models import load_model
from src.pipeline.storage import Store
from src.transform.clean import clean_teams, clean_upcoming_games

SCHEMA_VERSION = 1
SPURS = 1610612759
FILE = "publish/spurs.json"
TEAM_STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "reb", "ast", "stl", "blk", "tov"]
PLAYER_STATS = ["min", "pts", "reb", "ast", "stl", "blk", "tov"]


def _date(value) -> str:
    return pd.Timestamp(value).date().isoformat()


def _record(games: pd.DataFrame) -> dict:
    wins = int(games["win"].sum())
    return {"wins": wins, "losses": len(games) - wins}


def _conference_rank(league: pd.DataFrame, names: dict, team_id: int) -> dict:
    """Place in the conference by win percentage. The NBA's tiebreakers aren't
    applied, so teams level on win percentage are reported as tied."""
    teams = clean_teams(
        pd.DataFrame(
            [
                {"id": i, "abbreviation": t["abbreviation"], "full_name": t["name"]}
                for i, t in names.items()
            ]
        )
    ).set_index("id")
    conference = teams.loc[team_id, "conference"]
    rivals = teams.index[teams["conference"] == conference]
    win_pct = league[league["team_id"].isin(rivals)].groupby("team_id")["win"].mean()
    return {
        "name": f"{conference}ern Conference",
        "rank": int((win_pct > win_pct[team_id]).sum()) + 1,
        "tied": bool((win_pct == win_pct[team_id]).sum() > 1),
    }


def _season_summary(
    games: pd.DataFrame, league: pd.DataFrame, names: dict, team_id: int
) -> dict:
    teams = league.groupby("team_id").agg(scored=("pts", "mean"), allowed=("opp_pts", "mean"))
    teams["margin"] = teams["scored"] - teams["allowed"]
    ranks = {
        "scored": teams["scored"].rank(ascending=False, method="min"),
        "allowed": teams["allowed"].rank(method="min"),
        "margin": teams["margin"].rank(ascending=False, method="min"),
    }
    return {
        "record": _record(games),
        "conference": _conference_rank(league, names, team_id),
        "home": _record(games[games["is_home"]]),
        "away": _record(games[~games["is_home"]]),
        "last_10": _record(games.tail(10)),
        "streak": int(compute_current_streak(games["win"])),
        "points_per_game": {
            name: {
                "value": round(float(teams.loc[team_id, name]), 1),
                "league_rank": int(rank[team_id]),
            }
            for name, rank in ranks.items()
        },
    }


def _strengths(team_box: pd.DataFrame, team_id: int, season: str) -> dict:
    """How the team ranks at the things that decide games. Rates come from
    season totals, so a slow game doesn't count as much as a fast one."""
    box = team_box[team_box["season"] == season]
    stats = ["fgm", "fga", "fg3m", "fta", "oreb", "dreb", "tov"]
    own = box.groupby("team_id")[stats].sum().astype(float)
    # In each game a team's opponent is the other row, so group by opponent_id.
    opp = box.groupby("opponent_id")[stats].sum().astype(float)

    def shooting(t):  # a three counts as 1.5 makes
        return (t["fgm"] + 0.5 * t["fg3m"]) / t["fga"]

    def turnovers(t):  # share of plays; 0.44 turns free throws into trips
        return t["tov"] / (t["fga"] + 0.44 * t["fta"] + t["tov"])

    rates = {  # name: (rate, whether higher is better)
        "shooting": (shooting(own), True),
        "opponent_shooting": (shooting(opp), False),
        "turnovers": (turnovers(own), False),
        "forced_turnovers": (turnovers(opp), True),
        "offensive_rebounding": (own["oreb"] / (own["oreb"] + opp["dreb"]), True),
        "defensive_rebounding": (own["dreb"] / (own["dreb"] + opp["oreb"]), True),
    }
    return {
        "teams": len(own),
        "ranked": {
            name: {
                "value": round(float(rate[team_id]), 3),
                "league_rank": int(
                    rate.rank(ascending=not higher_is_better, method="min")[team_id]
                ),
            }
            for name, (rate, higher_is_better) in rates.items()
        },
    }


def _by_opponent(games: pd.DataFrame, league: pd.DataFrame) -> dict:
    """Record against teams that are above .500 today, and everyone else."""
    win_pct = league.groupby("team_id")["win"].mean()
    winning = games["opponent_id"].map(win_pct) > 0.5
    return {"winning_teams": _record(games[winning]), "other_teams": _record(games[~winning])}


def _last_game(game, names: dict, team_box: pd.DataFrame, player_box: pd.DataFrame) -> dict:
    box = team_box[team_box["game_id"] == game.game_id].set_index("team_id")
    players = player_box[
        (player_box["game_id"] == game.game_id) & (player_box["team_id"] == game.team_id)
    ].sort_values(["pts", "reb", "ast"], ascending=False)
    return {
        "date": _date(game.game_date),
        "opponent": names[game.opponent_id],
        "is_home": bool(game.is_home),
        "won": bool(game.win),
        "points": int(game.pts),
        "opponent_points": int(game.opp_pts),
        "team_stats": {s: int(box.loc[game.team_id, s]) for s in TEAM_STATS},
        "opponent_stats": {s: int(box.loc[game.opponent_id, s]) for s in TEAM_STATS},
        "players": [
            {
                "name": p["player_name"],
                **{s: int(p[s]) for s in PLAYER_STATS},
                "plus_minus": int(p["plus_minus"]),
            }
            for p in players.to_dict("records")
        ],
    }


def _players(
    player_box: pd.DataFrame, team_id: int, season: str, recent_games: set
) -> list[dict]:
    """Season averages for games played with this team, highest scorers first.
    `last_10` covers the team's last 10 games, so `games` there can be lower."""
    box = player_box[(player_box["team_id"] == team_id) & (player_box["season"] == season)]
    averages = box.groupby(["player_id", "player_name"]).agg(
        games=("game_id", "size"), **{s: (s, "mean") for s in PLAYER_STATS}
    )
    averages = averages.sort_values("pts", ascending=False).reset_index()
    recent = box[box["game_id"].isin(recent_games)].groupby("player_id")["pts"].agg(
        ["size", "mean"]
    )
    return [
        {
            "name": p["player_name"],
            "games": int(p["games"]),
            **{s: round(float(p[s]), 1) for s in PLAYER_STATS},
            "last_10": {
                "games": int(recent.loc[p["player_id"], "size"]),
                "pts": round(float(recent.loc[p["player_id"], "mean"]), 1),
            }
            if p["player_id"] in recent.index
            else None,
        }
        for p in averages.to_dict("records")
    ]


def _upcoming(store: Store, logs: pd.DataFrame, names: dict, team_id: int) -> list[dict]:
    """The team's predicted games, soonest first. `comparison` holds each
    side's numbers going in. They are inputs to the model, not a claim about
    which of them decided the prediction."""
    schedule = store.latest("bronze/schedule")
    if schedule is None or schedule.empty or not store.has("gold/predictions"):
        return []
    details = schedule.drop_duplicates("GAME_ID").set_index("GAME_ID")
    games = clean_upcoming_games(schedule.drop(columns="_fetched_at"))
    games["game_date"] = pd.to_datetime(games["game_date"])
    frame = build_scoring_frame(games, logs)
    if frame.empty:
        return []

    predictions = store.read("gold/predictions")
    predictions = predictions[
        predictions["prediction_date"] == predictions["prediction_date"].max()
    ]
    finished = set(logs["game_id"])
    frame = frame.merge(
        predictions[["game_id", "home_win_probability", "scored_at"]], on="game_id"
    ).sort_values("game_date")

    upcoming = []
    for game in frame.to_dict("records"):
        if team_id not in (game["home_team_id"], game["away_team_id"]):
            continue
        if game["game_id"] in finished:
            continue
        is_home = game["home_team_id"] == team_id
        us, them = ("home", "away") if is_home else ("away", "home")
        probability = game["home_win_probability"]
        info = details.loc[game["game_id"]]
        upcoming.append({
            "date": _date(game["game_date"]),
            "tipoff": str(info["GAME_STATUS_TEXT"]).strip(),
            "arena": info["ARENA_NAME"] if pd.notna(info["ARENA_NAME"]) else None,
            "opponent": names[game[f"{them}_team_id"]],
            "is_home": is_home,
            "win_probability": round(float(probability if is_home else 1 - probability), 3),
            "predicted_at": pd.Timestamp(game["scored_at"]).isoformat(),
            "comparison": {
                label: {
                    "rating": round(float(game[f"{side}_elo_rating"])),
                    "win_pct": round(float(game[f"{side}_win_pct_season_to_date"]), 3),
                    "margin_last_10": round(float(game[f"{side}_rolling_net_rating_10"]), 1),
                    "rest_days": int(game[f"{side}_rest_days"]),
                }
                for label, side in (("team", us), ("opponent", them))
            },
        })
    return upcoming


def _graded(results: pd.DataFrame) -> dict | None:
    if results.empty:
        return None
    metrics = evaluate_predictions(
        results["home_win"].astype(int), results["home_win_probability"].to_numpy()
    )
    return {
        "games": len(results),
        "correct": int(results["correct"].sum()),
        "accuracy": round(float(metrics["accuracy"]), 3),
        "home_team_baseline": round(float(metrics["naive_home_court_accuracy"]), 3),
    }


def _track_record(store: Store, names: dict, team_id: int) -> dict:
    """Live results are games predicted before tip-off. The backtest is the
    model's score on this season before it went live; keep the two apart."""
    info = load_model(store)[1]
    test = info["test_current_season"]
    record = {
        "model": info["model"],
        "trained_through": info["trained_through"],
        "backtest": test and {
            "games": test["games"],
            "accuracy": round(test["accuracy"], 3),
            "home_team_baseline": round(test["naive_home_court_accuracy"], 3),
        },
        "live_league": None,
        "live_team": None,
        "recent": [],
    }
    if not store.has("gold/prediction_results"):
        return record
    results = store.read("gold/prediction_results").sort_values(["game_date", "game_id"])
    ours = results[(results["home_team_id"] == team_id) | (results["away_team_id"] == team_id)]
    record["live_league"], record["live_team"] = _graded(results), _graded(ours)
    for game in ours.tail(10).iloc[::-1].to_dict("records"):
        is_home = game["home_team_id"] == team_id
        probability = game["home_win_probability"]
        record["recent"].append({
            "date": _date(game["game_date"]),
            "opponent": names[game["away_team_id" if is_home else "home_team_id"]],
            "win_probability": round(float(probability if is_home else 1 - probability), 3),
            "won": bool(game["home_win"]) == is_home,
            "correct": bool(game["correct"]),
        })
    return record


def build_team_page(store: Store, team_id: int = SPURS) -> dict:
    logs = store.read("silver/team_game_logs").sort_values(["game_date", "game_id"])
    logs["rating"] = compute_elo_ratings(logs)
    season = logs["season"].iloc[-1]
    league = logs[logs["season"] == season]
    games = league[league["team_id"] == team_id]
    if games.empty:
        raise ValueError(f"No {season} games for team {team_id}")

    raw = store.latest(f"bronze/team_game_logs/{season}")
    names = {
        int(t["TEAM_ID"]): {"abbreviation": t["TEAM_ABBREVIATION"], "name": t["TEAM_NAME"]}
        for t in raw.drop_duplicates("TEAM_ID").to_dict("records")
    }
    team_box, player_box = store.read("silver/team_box_scores"), store.read(
        "silver/player_box_scores"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "season": season,
        "data_through": _date(league["game_date"].max()),
        "team": names[team_id],
        "summary": _season_summary(games, league, names, team_id),
        "strengths": _strengths(team_box, team_id, season),
        "by_opponent": _by_opponent(games, league),
        "last_game": _last_game(
            next(games.tail(1).itertuples()), names, team_box, player_box
        ),
        "upcoming": _upcoming(store, logs.drop(columns="rating"), names, team_id),
        "track_record": _track_record(store, names, team_id),
        "games": [
            {
                "date": _date(g.game_date),
                "opponent": names[g.opponent_id]["abbreviation"],
                "is_home": bool(g.is_home),
                "won": bool(g.win),
                "points": int(g.pts),
                "opponent_points": int(g.opp_pts),
                "rating_before": round(g.rating),
            }
            for g in games.itertuples()
        ],
        "players": _players(player_box, team_id, season, set(games["game_id"].tail(10))),
    }


def publish(store: Store, bucket: str | None = None, client=None) -> int:
    """Write spurs.json locally and, if a public bucket is set, upload it."""
    # allow_nan=False: browsers can't read NaN, so fail here instead.
    body = json.dumps(build_team_page(store), allow_nan=False, separators=(",", ":")).encode()
    store.write_bytes(FILE, body)
    if bucket:
        if client is None:
            import boto3

            client = boto3.client("s3")
        client.put_object(
            Bucket=bucket, Key="spurs.json", Body=body,
            ContentType="application/json", CacheControl="public, max-age=300",
        )
    return len(body)
