from src.modeling.registry import (
    PRODUCTION_ALIAS,
    STAGING_ALIAS,
    pick_better_model,
    promote_model,
)


def test_pick_better_model_promotes_when_no_incumbent():
    assert pick_better_model({"log_loss": 0.7}, None) is True


def test_pick_better_model_promotes_lower_log_loss():
    candidate = {"log_loss": 0.60, "accuracy": 0.60}
    incumbent = {"log_loss": 0.65, "accuracy": 0.70}
    assert pick_better_model(candidate, incumbent) is True


def test_pick_better_model_rejects_higher_log_loss_even_with_better_accuracy():
    """Ranked by calibration (log_loss), not raw accuracy (PLAN.md section 4)."""
    candidate = {"log_loss": 0.70, "accuracy": 0.75}
    incumbent = {"log_loss": 0.60, "accuracy": 0.65}
    assert pick_better_model(candidate, incumbent) is False


class _FakeModelVersion:
    def __init__(self, run_id, version):
        self.run_id = run_id
        self.version = version


class _FakeRun:
    def __init__(self, metrics):
        self.data = type("Data", (), {"metrics": metrics})()


class _FakeMlflowClient:
    """Minimal stand-in for mlflow.MlflowClient covering only what
    promote_model calls, so the promotion flow is testable without a
    real Unity Catalog Model Registry."""

    def __init__(self, production_metrics=None):
        self._production_metrics = production_metrics
        self.set_alias_calls = []

    def get_model_version_by_alias(self, name, alias):
        if self._production_metrics is None:
            raise ValueError("no Production alias set")
        return _FakeModelVersion(run_id="incumbent-run", version="1")

    def get_run(self, run_id):
        return _FakeRun(self._production_metrics)

    def set_registered_model_alias(self, name, alias, version):
        self.set_alias_calls.append((name, alias, version))


def test_promote_model_sets_production_when_no_incumbent_exists():
    client = _FakeMlflowClient(production_metrics=None)
    alias = promote_model(client, "cat.gold.nba_model", "2", {"log_loss": 0.6})
    assert alias == PRODUCTION_ALIAS
    assert client.set_alias_calls == [("cat.gold.nba_model", PRODUCTION_ALIAS, "2")]


def test_promote_model_sets_staging_when_candidate_worse_than_incumbent():
    client = _FakeMlflowClient(production_metrics={"log_loss": 0.5})
    alias = promote_model(client, "cat.gold.nba_model", "3", {"log_loss": 0.6})
    assert alias == STAGING_ALIAS
    assert client.set_alias_calls == [("cat.gold.nba_model", STAGING_ALIAS, "3")]
