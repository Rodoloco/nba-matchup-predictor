"""Shared MLflow logging helpers for train.py/train_xgboost.py
(PLAN.md section 4, point 4): every run should log feature importance
and the exact Delta table version it trained on, not just params/metrics
-- Delta's time travel (`VERSION AS OF <version>`) is what makes a run
reproducible from that logged version alone.

No top-level mlflow/delta imports: both are Databricks-runtime-only, and
these helpers are only ever called from inside a Databricks entrypoint's
main(), same lazy-import pattern as the rest of src/modeling/.
"""


def log_feature_importance(mlflow, feature_names: list[str], importances) -> None:
    payload = {name: float(value) for name, value in zip(feature_names, importances, strict=True)}
    mlflow.log_dict(payload, "feature_importance.json")


def log_delta_table_versions(mlflow, spark, table_names: list[str]) -> None:
    from delta.tables import DeltaTable  # noqa: PLC0415 (Databricks-runtime-only)

    for table in table_names:
        version = DeltaTable.forName(spark, table).history(1).collect()[0]["version"]
        mlflow.log_param(f"delta_version__{table.split('.')[-1]}", version)
