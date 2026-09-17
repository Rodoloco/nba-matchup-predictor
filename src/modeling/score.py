# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/modeling -> files
del _sys, _nb
"""Batch inference -- referenced by databricks.yml's nba_daily_pipeline
job as the score_upcoming_matchups task (PLAN.md section 5 & Phase 6). Loads the
current Production model from the Unity Catalog Model Registry, scores
silver.upcoming_games using each team's current form, and upserts into
gold.predictions.

This is the daily-refresh path PLAN.md section 5 describes: today's
predictions always use whatever model is currently Production, not a
freshly retrained one (retraining is the separate weekly train_xgboost
run). Runs on a Databricks job cluster; imports mlflow lazily so
src/modeling/state.py stays importable/unit-testable without it.
"""

import pandas as pd
from delta.tables import DeltaTable

from src.modeling.dataset import feature_matrix_columns
from src.modeling.registry import PRODUCTION_ALIAS
from src.modeling.state import build_scoring_frame
from src.modeling.train import prepare_xy
from src.modeling.train_xgboost import REGISTERED_MODEL_NAME
from src.quality.checks import assert_min_row_count, assert_no_nulls, assert_unique_key


def _upsert(pdf: pd.DataFrame, catalog: str, table: str, keys: list[str], not_null_cols=None):
    full_table = f"{catalog}.{table}"

    assert_min_row_count(pdf, min_rows=1, table=full_table)
    assert_no_nulls(pdf, columns=not_null_cols or keys, table=full_table)
    assert_unique_key(pdf, keys=keys, table=full_table)

    spark_df = spark.createDataFrame(pdf)  # noqa: F821 (Databricks-provided)

    if not spark.catalog.tableExists(full_table):  # noqa: F821
        spark_df.write.format("delta").saveAsTable(full_table)
        return

    target = DeltaTable.forName(spark, full_table)  # noqa: F821
    condition = " AND ".join(f"target.{k} = source.{k}" for k in keys)
    (
        target.alias("target")
        .merge(spark_df.alias("source"), condition)
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


def main():
    import mlflow

    catalog = dbutils.widgets.get("catalog")  # noqa: F821 (Databricks-provided)
    mlflow.set_registry_uri("databricks-uc")

    upcoming_games = spark.table(f"{catalog}.silver.upcoming_games").toPandas()  # noqa: F821
    team_game_logs = spark.table(  # noqa: F821
        f"{catalog}.silver.team_game_logs"
    ).toPandas()

    scoring_frame = build_scoring_frame(upcoming_games, team_game_logs)
    if scoring_frame.empty:
        return

    model_uri = f"models:/{catalog}.gold.{REGISTERED_MODEL_NAME}@{PRODUCTION_ALIAS}"
    try:
        model = mlflow.pyfunc.load_model(model_uri)
    except Exception:
        print(f"No Production model found at {model_uri} — skipping scoring until weekly retrain completes.")
        return

    X, _ = prepare_xy(scoring_frame.assign(home_win=0), feature_matrix_columns())
    home_win_probability = model.predict(X)
    if hasattr(home_win_probability, "ndim") and home_win_probability.ndim == 2:
        home_win_probability = home_win_probability[:, 1]

    predictions = pd.DataFrame(
        {
            "game_id": scoring_frame["game_id"],
            "game_date": scoring_frame["game_date"],
            "home_team_id": scoring_frame["home_team_id"],
            "away_team_id": scoring_frame["away_team_id"],
            "home_win_probability": home_win_probability,
            "predicted_home_win": home_win_probability >= 0.5,
            "model_uri": model_uri,
            "scored_at": pd.Timestamp.now(),
        }
    )
    _upsert(
        predictions,
        catalog,
        "gold.predictions",
        keys=["game_id"],
        not_null_cols=["game_id", "home_win_probability"],
    )


if __name__ == "__main__":
    main()
