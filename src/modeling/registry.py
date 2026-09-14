"""Model promotion decisions for the Unity Catalog Model Registry
(PLAN.md section 4, point 5): best model per season promoted, not just
left in an experiment.

pick_better_model is pure and testable without MLflow; promote_model
is the thin Databricks-only wrapper that acts on its decision.
"""

STAGING_ALIAS = "Staging"
PRODUCTION_ALIAS = "Production"


def pick_better_model(candidate_metrics: dict, incumbent_metrics: dict | None) -> bool:
    """True if candidate should replace incumbent as Production. Ranked by
    log_loss (calibration-sensitive, PLAN.md section 4 point 6), not raw
    accuracy -- a model can match accuracy while being worse-calibrated.
    No incumbent (first run ever) always promotes."""
    if incumbent_metrics is None:
        return True
    return candidate_metrics["log_loss"] < incumbent_metrics["log_loss"]


def promote_model(client, registered_name: str, model_version: str, candidate_metrics: dict):
    """Compare candidate_metrics to the current Production alias's run
    metrics (if any) and set the candidate's alias to Production or
    Staging accordingly. `client` is an mlflow.MlflowClient, passed in
    rather than constructed here so this stays testable with a fake.
    """
    incumbent_metrics = None
    try:
        incumbent_version = client.get_model_version_by_alias(registered_name, PRODUCTION_ALIAS)
        incumbent_run = client.get_run(incumbent_version.run_id)
        incumbent_metrics = incumbent_run.data.metrics
    except Exception:  # noqa: BLE001, S110 (backend-specific "alias not found" varies by client)
        pass  # no Production alias set yet -- first promotion

    promote = pick_better_model(candidate_metrics, incumbent_metrics)
    alias = PRODUCTION_ALIAS if promote else STAGING_ALIAS
    client.set_registered_model_alias(registered_name, alias, model_version)
    return alias
