"""Trial: does knowing who is injured improve the predictions?

A second model, the live model plus injury columns, predicts each day's games
beside the live one. Nothing here is published: src/pipeline/publish.py never
reads these files, and a failure here can't stop the daily run.

    bronze/injury_reports/       one PDF per game date, never replaced
    silver/injury_reports        every listed player
    gold/injury_trial            both models' prediction for the same game
    gold/injury_trial_results    the same, with who won
    models/injury_trial.*        the trial model and its scores
"""

import io
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd

from src.features.injuries import INJURY_COLUMNS, add_to_games, build_injury_features
from src.ingestion.injury_reports import fetch_report, parse_report, pdf_to_text
from src.modeling.dataset import build_model_frame
from src.modeling.evaluate import evaluate_predictions
from src.modeling.split import season_start_year
from src.modeling.state import build_scoring_frame
from src.pipeline.models import CANDIDATES, load_model, to_matrix
from src.pipeline.seasons import current_season_start_year
from src.pipeline.steps import NOT_STARTED
from src.pipeline.storage import Store
from src.quality.checks import assert_no_nulls
from src.transform.clean import clean_upcoming_games

TRAINING_SEASONS = 4  # completed ones, the same as the live model
REPORTS = "bronze/injury_reports"
NO_REPORT = f"{REPORTS}/no_report.json"
MODEL = "models/injury_trial"
SIDES = ("home", "away")


def ingest_reports(store: Store, today: date, fetch=fetch_report) -> int:
    """Download the report for today and for every past game date that has
    none, so the first run is the backfill and a missed day is filled in."""
    logs = store.read("silver/team_game_logs")
    first = current_season_start_year(today) - TRAINING_SEASONS
    dates = logs.loc[season_start_year(logs["game_date"]) >= first, "game_date"]
    none_exists = set(json.loads(store.path(NO_REPORT).read_text())) if store.exists(
        NO_REPORT
    ) else set()
    wanted = sorted({d.date() for d in dates} | {today})
    saved = 0
    try:
        for day in wanted:
            name = f"{REPORTS}/{day}.pdf"
            if store.exists(name) or str(day) in none_exists:
                continue
            pdf = fetch(day)
            if pdf is not None:
                store.write_bytes(name, pdf)
                saved += 1
            elif day < today:  # today's may just be late
                none_exists.add(str(day))
    finally:
        store.write_bytes(NO_REPORT, json.dumps(sorted(none_exists)).encode())
    return saved


def build_reports(store: Store, to_text=pdf_to_text) -> pd.DataFrame:
    """Read the PDFs that aren't in the silver table yet. A report also lists
    the next day's games; only its own day's rows are kept."""
    table = "silver/injury_reports"
    done = store.read(table) if store.has(table) else None
    seen = set() if done is None else set(done["game_date"].dt.strftime("%Y-%m-%d"))
    parts = [] if done is None else [done]
    for path in sorted(store.path(REPORTS).glob("*.pdf")):
        if path.stem in seen:
            continue
        rows = parse_report(to_text(path.read_bytes()))
        parts.append(rows[rows["game_date"] == pd.Timestamp(path.stem)])
    if not parts:
        return pd.DataFrame()
    reports = pd.concat(parts, ignore_index=True)
    assert_no_nulls(reports, ["game_date", "team", "player_name", "status"], table)
    store.write(table, reports)
    return reports


def _team_ids(store: Store) -> dict[str, int]:
    """Abbreviation -> id, from the newest team results."""
    seasons = sorted(p.name for p in store.path("bronze/team_game_logs").iterdir())
    raw = store.latest(f"bronze/team_game_logs/{seasons[-1]}")
    return dict(zip(raw["TEAM_ABBREVIATION"], raw["TEAM_ID"].astype("int64"), strict=True))


def _todays_games(store: Store, today: date) -> pd.DataFrame:
    """Today's unstarted games with the live model's feature columns."""
    schedule = store.latest("bronze/schedule")
    if schedule is None or schedule.empty:
        return pd.DataFrame()
    games = clean_upcoming_games(schedule)
    games["game_date"] = pd.to_datetime(games["game_date"])
    frame = build_scoring_frame(games, store.read("silver/team_game_logs"))
    if frame.empty:
        return frame
    status = schedule.drop_duplicates("GAME_ID", keep="last").set_index("GAME_ID")
    open_ids = status.index[status["GAME_STATUS_ID"].astype(int) == NOT_STARTED]
    return frame[(frame["game_date"] == pd.Timestamp(today)) & frame["game_id"].isin(open_ids)]


def injury_features(store: Store, reports: pd.DataFrame, upcoming: pd.DataFrame):
    logs = store.read("silver/team_game_logs")[["game_id", "team_id", "game_date", "season"]]
    if not upcoming.empty:
        season = logs.loc[logs["game_date"].idxmax(), "season"]
        ahead = [
            upcoming[["game_id", f"{side}_team_id", "game_date"]]
            .set_axis(["game_id", "team_id", "game_date"], axis=1)
            .assign(season=season)
            for side in SIDES
        ]
        logs = pd.concat([logs, *ahead], ignore_index=True)
    injuries = reports.assign(team_id=reports["team"].map(_team_ids(store)))
    return build_injury_features(logs, store.read("silver/player_box_scores"), injuries)


def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
    X = to_matrix(frame)
    for side in SIDES:
        for column in INJURY_COLUMNS:
            X[f"{side}_{column}"] = frame[f"{side}_{column}"].astype(float)
    return X


def train(store: Store, features: pd.DataFrame, today: date, version: str) -> dict:
    """Fit the live model's algorithm with the injury columns added. Both are
    also tested on the current season after training on earlier ones only."""
    labels = store.read("gold/matchup_labels")
    frame = build_model_frame(store.read("gold/matchup_features"), labels)
    frame = frame.merge(labels[["game_id", "home_team_id", "away_team_id"]], on="game_id")
    frame = add_to_games(frame, features)
    current = current_season_start_year(today)
    season = season_start_year(frame["game_date"])
    past = frame[season.between(current - TRAINING_SEASONS, current - 1)]
    test = frame[season == current]
    if past.empty:
        raise ValueError("No past games have an injury report; the backfill found nothing")

    algorithm = load_model(store)[1]["model"]

    def fit(rows, matrix):
        return CANDIDATES[algorithm]().fit(matrix(rows), rows["home_win"].astype(int))

    def test_score(matrix):
        chance = fit(past, matrix).predict_proba(matrix(test))[:, 1]
        return evaluate_predictions(test["home_win"].astype(int), chance)

    info = {"version": version, "model": algorithm, "trained_on": len(past) + len(test)}
    if len(test):
        info["test_current_season"] = {
            "games": len(test),
            "without_injuries": test_score(to_matrix),
            "with_injuries": test_score(_matrix),
        }
    buffer = io.BytesIO()
    joblib.dump({"model": fit(pd.concat([past, test]), _matrix), "info": info}, buffer)
    store.write_bytes(f"{MODEL}.joblib", buffer.getvalue())
    store.write_bytes(f"{MODEL}.json", json.dumps(info, indent=2).encode())
    return info


def score(store: Store, features: pd.DataFrame, upcoming: pd.DataFrame, today: date) -> int:
    """Save both models' predictions for today's games, side by side."""
    live = store.read("gold/predictions")
    live = live[live["prediction_date"] == pd.Timestamp(today)]
    games = add_to_games(upcoming, features).merge(
        live[["game_id", "home_win_probability", "model_version"]], on="game_id"
    )
    if games.empty:
        return 0
    saved = joblib.load(store.path(f"{MODEL}.joblib"))
    injury_columns = [f"{side}_{column}" for side in SIDES for column in INJURY_COLUMNS]
    rows = games[["game_id", "game_date", "home_team_id", "away_team_id", *injury_columns]].copy()
    rows["live_probability"] = games["home_win_probability"]
    rows["trial_probability"] = saved["model"].predict_proba(_matrix(games))[:, 1].astype(float)
    rows["live_version"] = games["model_version"]
    rows["trial_version"] = saved["info"]["version"]
    rows["scored_at"] = pd.Timestamp.now(tz="UTC")
    table = "gold/injury_trial"
    if store.has(table):
        rows = pd.concat([store.read(table), rows], ignore_index=True)
    rows = rows.drop_duplicates("game_id", keep="last")
    assert_no_nulls(rows, ["game_id", "live_probability", "trial_probability"], table)
    store.write(table, rows)
    return len(games)


def compare(store: Store) -> dict | None:
    """Grade both models on the same finished games."""
    if not store.has("gold/injury_trial"):
        return None
    logs = store.read("silver/team_game_logs")
    winners = logs[["game_id", "team_id", "win"]].set_axis(
        ["game_id", "home_team_id", "home_win"], axis=1
    )
    graded = store.read("gold/injury_trial").merge(winners, on=["game_id", "home_team_id"])
    if graded.empty:
        return None
    store.write("gold/injury_trial_results", graded)
    won = graded["home_win"].astype(int)
    scores = {
        name: evaluate_predictions(won, graded[f"{name}_probability"].to_numpy())
        for name in ("live", "trial")
    }
    return {
        "games": len(graded),
        "different_picks": int(np.sum(
            (graded["live_probability"] >= 0.5) != (graded["trial_probability"] >= 0.5)
        )),
        **{
            f"{name}_{metric}": round(float(scores[name][metric]), 4)
            for metric in ("accuracy", "log_loss")
            for name in scores
        },
    }


def run(store: Store, today: date, retrain: bool, fetch=fetch_report, to_text=pdf_to_text) -> None:
    print(f"Injury trial: {ingest_reports(store, today, fetch)} reports downloaded")
    reports = build_reports(store, to_text)
    if reports.empty:
        print("Injury trial: no reports yet")
        return
    upcoming = _todays_games(store, today)
    features = injury_features(store, reports, upcoming)
    if retrain or not store.exists(f"{MODEL}.joblib"):
        version = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        print("Injury trial model:", json.dumps(train(store, features, today, version)))
    if not upcoming.empty:
        print(f"Injury trial: {score(store, features, upcoming, today)} games predicted")
    if comparison := compare(store):
        print("Injury trial so far:", json.dumps(comparison))
