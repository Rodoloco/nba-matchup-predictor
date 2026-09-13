"""Evaluation metrics for matchup-winner models (PLAN.md section 4, point 6).

Report accuracy, log-loss, and calibration -- not just accuracy, since
the NBA's historical home-court base rate (~58-60%) is a naive baseline
that's easy to beat without the model doing anything useful.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss


def naive_home_court_accuracy(y_true: pd.Series) -> float:
    """Accuracy of always predicting the home team wins -- the floor any
    real model must clear to be worth deploying."""
    return float((y_true == True).mean())


def calibration_table(y_true: pd.Series, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """A well-calibrated 65% predicted win probability should win ~65% of
    the time. Buckets predictions into n_bins and compares mean predicted
    probability to actual win rate per bucket."""
    bins = pd.cut(y_prob, bins=n_bins, include_lowest=True)
    table = pd.DataFrame({"y_true": y_true.to_numpy(), "y_prob": y_prob, "bin": bins})
    grouped = table.groupby("bin", observed=True).agg(
        predicted_mean=("y_prob", "mean"),
        actual_rate=("y_true", "mean"),
        n=("y_true", "size"),
    )
    return grouped.reset_index()


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "naive_home_court_accuracy": naive_home_court_accuracy(y_true),
    }
