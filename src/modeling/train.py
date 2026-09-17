# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/modeling -> files
del _sys, _nb
"""Baseline model training -- referenced by databricks.yml's
nba_weekly_retrain job as the train_baseline task. Fits logistic
regression on gold.matchup_features/matchup_labels, evaluates against a
time-based val/test split, and logs params/metrics/feature importance/
Delta table versions/model to MLflow (PLAN.md section 4, points 2-6).
This is the accuracy/log-loss floor XGBoost (Phase 5) must beat, not the
final model.

Runs on a Databricks job cluster with MLflow available; imports mlflow
lazily inside main() so src/modeling/dataset.py, split.py, and
evaluate.py stay importable (and unit-testable) without it installed.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.dataset import build_model_frame, feature_matrix_columns
from src.modeling.evaluate import evaluate_predictions
from src.modeling.mlflow_utils import log_delta_table_versions, log_feature_importance
from src.modeling.split import time_based_split

TEST_SEASON_START_YEAR = 2025


def prepare_xy(df, feature_cols):
    X = df[feature_cols].copy()
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
    y = df["home_win"].astype(int)
    return X, y


def main():
    import mlflow

    catalog = dbutils.widgets.get("catalog")  # noqa: F821 (Databricks-provided)
    features_table = f"{catalog}.gold.matchup_features"
    labels_table = f"{catalog}.gold.matchup_labels"

    matchup_features = spark.table(features_table).toPandas()  # noqa: F821
    matchup_labels = spark.table(labels_table).toPandas()  # noqa: F821

    model_frame = build_model_frame(matchup_features, matchup_labels)
    train_df, val_df, _test_df = time_based_split(model_frame, TEST_SEASON_START_YEAR)

    feature_cols = feature_matrix_columns()
    X_train, y_train = prepare_xy(train_df, feature_cols)
    X_val, y_val = prepare_xy(val_df, feature_cols)

    with mlflow.start_run(run_name="baseline_logistic_regression"):
        params = {"max_iter": 1000, "C": 1.0}
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("val_rows", len(X_val))
        log_delta_table_versions(mlflow, spark, [features_table, labels_table])  # noqa: F821

        model = make_pipeline(StandardScaler(), LogisticRegression(**params))
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, val_prob)
        mlflow.log_metrics(metrics)

        coefficients = model.named_steps["logisticregression"].coef_[0]
        log_feature_importance(mlflow, feature_cols, coefficients)

        mlflow.sklearn.log_model(model, artifact_path="model")

        if metrics["accuracy"] <= metrics["naive_home_court_accuracy"]:
            raise ValueError(
                f"Baseline model ({metrics['accuracy']:.3f}) did not beat the "
                f"naive home-court baseline ({metrics['naive_home_court_accuracy']:.3f})"
            )


if __name__ == "__main__":
    main()
