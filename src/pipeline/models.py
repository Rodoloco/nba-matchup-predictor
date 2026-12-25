"""Train, choose, save and load the matchup model without MLflow.

1. Choose: fit each candidate on three seasons, compare log loss on the last
   completed season.
2. Report: refit the winner on all four and test on the current season, which
   played no part in the choice.
3. Ship: refit the winner on everything.
"""

import io
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.engineer import build_matchup_features, build_matchup_labels
from src.modeling.dataset import build_model_frame, feature_matrix_columns
from src.modeling.evaluate import evaluate_predictions
from src.modeling.split import season_start_year
from src.pipeline.storage import Store

MAX_REST_DAYS = 10  # season openers would otherwise show ~180 days of rest
CANDIDATES = {
    "logistic_regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "xgboost": lambda: XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="logloss"
    ),
}


def to_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame[feature_matrix_columns()].astype(float)
    for col in ("home_rest_days", "away_rest_days"):
        X[col] = X[col].clip(upper=MAX_REST_DAYS)
    return X


def predict_home_win(model, frame: pd.DataFrame) -> np.ndarray:
    """Probability (not the 0/1 pick) that the home team wins."""
    return model.predict_proba(to_matrix(frame))[:, 1].astype(float)


def _fit(name: str, frame: pd.DataFrame):
    return CANDIDATES[name]().fit(to_matrix(frame), frame["home_win"].astype(int))


def _evaluate(model, frame: pd.DataFrame) -> dict:
    metrics = evaluate_predictions(frame["home_win"].astype(int), predict_home_win(model, frame))
    return {"games": len(frame), **metrics}


def build_gold(store: Store) -> pd.DataFrame:
    logs = store.read("silver/team_game_logs")
    features, labels = build_matchup_features(logs), build_matchup_labels(logs)
    store.write("gold/matchup_features", features)
    store.write("gold/matchup_labels", labels)
    return build_model_frame(features, labels)


def train(store: Store, frame: pd.DataFrame, current_season: int, version: str) -> dict:
    season = season_start_year(frame["game_date"])
    history = frame[season.between(current_season - 4, current_season - 2)]
    validation = frame[season == current_season - 1]
    test = frame[season == current_season]
    if history.empty or validation.empty:
        raise ValueError("Not enough past seasons to train; run the backfill first")

    comparison = {name: _evaluate(_fit(name, history), validation) for name in CANDIDATES}
    winner = min(comparison, key=lambda name: comparison[name]["log_loss"])
    completed = pd.concat([history, validation])
    info = {
        "version": version,
        "model": winner,
        "validation": comparison,
        "test_current_season": _evaluate(_fit(winner, completed), test) if len(test) else None,
        "trained_through": str(frame["game_date"].max().date()),
    }

    buffer = io.BytesIO()
    joblib.dump({"model": _fit(winner, pd.concat([completed, test])), "info": info}, buffer)
    store.write_bytes(f"models/history/{version}.joblib", buffer.getvalue())
    store.write_bytes(f"models/history/{version}.json", json.dumps(info, indent=2).encode())
    store.write_bytes("models/current.joblib", buffer.getvalue())
    return info


def load_model(store: Store):
    if not store.exists("models/current.joblib"):
        raise FileNotFoundError("No trained model yet; run the retrain command first")
    saved = joblib.load(store.path("models/current.joblib"))
    return saved["model"], saved["info"]
