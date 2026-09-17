# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/modeling -> files
del _sys, _nb
"""XGBoost iteration -- referenced by databricks.yml's nba_weekly_retrain
job as the train_xgboost task (PLAN.md section 4, points 3 & 5).
Gradient-boosted trees are typically the strongest tabular performer for
this kind of problem; this is what gets promoted to the Unity Catalog
Model Registry if it beats the current Production alias.

Runs on a Databricks job cluster with MLflow/Unity Catalog available;
mlflow is imported lazily inside main() so this stays importable without
it, same as train.py.
"""

from xgboost import XGBClassifier

from src.modeling.dataset import build_model_frame, feature_matrix_columns
from src.modeling.evaluate import evaluate_predictions
from src.modeling.mlflow_utils import log_delta_table_versions, log_feature_importance
from src.modeling.registry import promote_model
from src.modeling.split import time_based_split
from src.modeling.train import prepare_xy

TEST_SEASON_START_YEAR = 2025
REGISTERED_MODEL_NAME = "nba_matchup_predictor"

PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "eval_metric": "logloss",
}


def main():
    import mlflow
    from mlflow import MlflowClient

    catalog = dbutils.widgets.get("catalog")  # noqa: F821 (Databricks-provided)
    mlflow.set_registry_uri("databricks-uc")
    features_table = f"{catalog}.gold.matchup_features"
    labels_table = f"{catalog}.gold.matchup_labels"

    matchup_features = spark.table(features_table).toPandas()  # noqa: F821
    matchup_labels = spark.table(labels_table).toPandas()  # noqa: F821

    model_frame = build_model_frame(matchup_features, matchup_labels)
    train_df, val_df, _test_df = time_based_split(model_frame, TEST_SEASON_START_YEAR)

    feature_cols = feature_matrix_columns()
    X_train, y_train = prepare_xy(train_df, feature_cols)
    X_val, y_val = prepare_xy(val_df, feature_cols)

    registered_name = f"{catalog}.gold.{REGISTERED_MODEL_NAME}"

    with mlflow.start_run(run_name="xgboost_matchup_predictor"):
        mlflow.log_params(PARAMS)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("val_rows", len(X_val))
        log_delta_table_versions(mlflow, spark, [features_table, labels_table])  # noqa: F821

        model = XGBClassifier(**PARAMS)
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, val_prob)
        mlflow.log_metrics(metrics)

        log_feature_importance(mlflow, feature_cols, model.feature_importances_)

        mlflow.xgboost.log_model(
            model, artifact_path="model", registered_model_name=registered_name
        )

        client = MlflowClient()
        latest_version = client.search_model_versions(f"name='{registered_name}'")[0].version
        alias = promote_model(client, registered_name, latest_version, metrics)
        mlflow.set_tag("promoted_alias", alias)


if __name__ == "__main__":
    main()
