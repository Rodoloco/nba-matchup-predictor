"""Pipeline steps: ingest -> silver -> (gold -> train) or score.

Same pure transforms the Databricks jobs use; only the I/O differs.
"""

from datetime import date

import pandas as pd

from src.modeling.evaluate import evaluate_predictions
from src.modeling.state import build_scoring_frame
from src.pipeline.models import load_model, predict_home_win
from src.pipeline.seasons import required_seasons
from src.pipeline.storage import FETCHED_AT, Store
from src.quality.checks import (
    DataQualityError,
    assert_min_row_count,
    assert_no_nulls,
    assert_unique_key,
)
from src.transform.clean import clean_box_scores, clean_team_game_logs, clean_upcoming_games

NOT_STARTED = 1  # GAME_STATUS_ID: 1 scheduled, 2 live, 3 final


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _ingest_seasons(store: Store, dataset: str, fetch, today: date, max_drop: float) -> None:
    """Snapshot the current season. Earlier seasons are downloaded only if
    missing, so the first run is the backfill. A response that lost more than
    max_drop of its rows is rejected as incomplete."""
    seasons = required_seasons(today)
    for season in seasons:
        name = f"bronze/{dataset}/{season}"
        is_current = season == seasons[-1]
        latest = store.latest(name)
        if latest is not None and not is_current:
            continue
        logs = fetch(season)
        if logs.empty:
            if is_current and latest is None:
                print(f"{dataset} {season}: no games yet")
                continue
            raise DataQualityError(f"{dataset} {season}: the API returned no games")
        if latest is not None and len(logs) < len(latest) * (1 - max_drop):
            raise DataQualityError(
                f"{dataset} {season}: {len(logs)} rows, but {len(latest)} already stored"
            )
        saved = store.add_snapshot(name, logs, _utc_now())
        print(f"{dataset} {season}: {len(logs)} rows{'' if saved else ', unchanged'}")


def ingest(store: Store, today: date, fetch_logs=None, fetch_schedule=None) -> None:
    """Download team results and the next week's schedule."""
    if fetch_logs is None or fetch_schedule is None:
        from src.ingestion.extract import extract_team_game_logs, extract_upcoming_games

        fetch_logs = fetch_logs or extract_team_game_logs
        fetch_schedule = fetch_schedule or extract_upcoming_games

    _ingest_seasons(store, "team_game_logs", fetch_logs, today, max_drop=0)
    store.add_snapshot("bronze/schedule", fetch_schedule(start_date=today), _utc_now())


def ingest_players(store: Store, today: date, fetch_players=None) -> None:
    """Download player box scores. Corrections can remove the odd row, so a
    1% drop is allowed."""
    if fetch_players is None:
        from src.ingestion.extract import extract_player_game_logs

        fetch_players = extract_player_game_logs
    _ingest_seasons(store, "player_game_logs", fetch_players, today, max_drop=0.01)


def _finished_games(store: Store, dataset: str, today: date) -> pd.DataFrame:
    """The latest snapshot of every season, without games still in progress."""
    latest = [store.latest(f"bronze/{dataset}/{s}") for s in required_seasons(today)]
    raw = pd.concat([df for df in latest if df is not None], ignore_index=True)
    return raw[raw["WL"].notna()].drop(columns=FETCHED_AT)


def _teams(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw[["TEAM_ABBREVIATION", "TEAM_ID"]]
        .drop_duplicates()
        .set_axis(["abbreviation", "id"], axis=1)
    )


def build_silver(store: Store, today: date) -> pd.DataFrame:
    raw = _finished_games(store, "team_game_logs", today)
    logs = clean_team_game_logs(raw, _teams(raw))
    logs["game_date"] = pd.to_datetime(logs["game_date"])

    table = "silver/team_game_logs"
    assert_min_row_count(logs, 1, table)
    assert_no_nulls(logs, ["game_id", "team_id", "game_date", "pts", "opp_pts"], table)
    assert_unique_key(logs, ["game_id", "team_id"], table)
    store.write(table, logs)
    return logs


def build_box_scores(store: Store, today: date) -> dict[str, int]:
    """Full stat lines for teams and players. Used for recaps, not predictions."""
    counts = {}
    for level, key in (("team", "team_id"), ("player", "player_id")):
        raw = _finished_games(store, f"{level}_game_logs", today)
        box = clean_box_scores(raw, _teams(raw), key)
        table = f"silver/{level}_box_scores"
        assert_min_row_count(box, 1, table)
        assert_no_nulls(box, ["game_id", key, "team_id", "game_date", "pts"], table)
        assert_unique_key(box, ["game_id", key], table)
        store.write(table, box)
        counts[level] = len(box)
    return counts


def score(store: Store, today: date, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Predict games that haven't started. One row per game per day is kept,
    and rows for started games are never touched, so accuracy can be measured
    on what was really predicted beforehand."""
    schedule = store.latest("bronze/schedule")
    if schedule is None or schedule.empty:
        print("No games scheduled in the next week")
        return pd.DataFrame()
    games = clean_upcoming_games(schedule)
    games["game_date"] = pd.to_datetime(games["game_date"])
    status = schedule.drop_duplicates("GAME_ID", keep="last").set_index("GAME_ID")
    open_ids = status.index[status["GAME_STATUS_ID"].astype(int) == NOT_STARTED]

    # The whole schedule goes in so rest days count games in between.
    frame = build_scoring_frame(games, store.read("silver/team_game_logs"))
    if not frame.empty:
        frame = frame[frame["game_id"].isin(open_ids) & (frame["game_date"] >= str(today))]
    if frame.empty:
        print("No unstarted games to predict")
        return frame

    model, info = load_model(store)
    predictions = frame[["game_id", "game_date", "home_team_id", "away_team_id"]].copy()
    predictions["home_win_probability"] = predict_home_win(model, frame)
    predictions["predicted_home_win"] = predictions["home_win_probability"] >= 0.5
    predictions["model_version"] = info["version"]
    predictions["prediction_date"] = pd.Timestamp(today)
    predictions["scored_at"] = now or pd.Timestamp.now(tz="UTC")

    table = "gold/predictions"
    if store.has(table):
        predictions = pd.concat([store.read(table), predictions], ignore_index=True)
    keys = ["game_id", "prediction_date"]
    predictions = predictions.drop_duplicates(keys, keep="last").reset_index(drop=True)
    assert_no_nulls(predictions, [*keys, "home_win_probability"], table)
    store.write(table, predictions)
    return predictions[predictions["prediction_date"] == pd.Timestamp(today)]


def track_accuracy(store: Store) -> dict | None:
    """Join each finished game to the last prediction made before it."""
    if not store.has("gold/predictions"):
        return None
    logs = store.read("silver/team_game_logs")
    results = logs[["game_id", "team_id", "win"]].rename(
        columns={"team_id": "home_team_id", "win": "home_win"}
    )
    last = store.read("gold/predictions").sort_values("scored_at").drop_duplicates(
        "game_id", keep="last"
    )
    graded = last.merge(results, on=["game_id", "home_team_id"], how="inner")
    if graded.empty:
        return None
    graded["correct"] = graded["predicted_home_win"] == graded["home_win"]
    store.write("gold/prediction_results", graded)
    metrics = evaluate_predictions(
        graded["home_win"].astype(int), graded["home_win_probability"].to_numpy()
    )
    return {"games": len(graded), **metrics}
