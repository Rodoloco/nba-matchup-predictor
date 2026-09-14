from src.modeling.mlflow_utils import log_feature_importance


class _FakeMlflow:
    def __init__(self):
        self.logged_dicts = []

    def log_dict(self, payload, artifact_file):
        self.logged_dicts.append((payload, artifact_file))


def test_log_feature_importance_pairs_names_with_values():
    fake_mlflow = _FakeMlflow()
    log_feature_importance(fake_mlflow, ["a", "b", "c"], [0.1, -0.2, 0.3])

    assert len(fake_mlflow.logged_dicts) == 1
    payload, artifact_file = fake_mlflow.logged_dicts[0]
    assert payload == {"a": 0.1, "b": -0.2, "c": 0.3}
    assert artifact_file == "feature_importance.json"


def test_log_feature_importance_casts_numpy_floats_to_python_float():
    import numpy as np

    fake_mlflow = _FakeMlflow()
    log_feature_importance(fake_mlflow, ["a"], np.array([0.5]))

    payload, _ = fake_mlflow.logged_dicts[0]
    assert type(payload["a"]) is float
