"""
Leakage guard for gold.matchup_features.

Every feature must be computable using only games strictly before the
target game's date. This test is the enforcement mechanism for the
leakage rule in PLAN.md section 3 — it should run in CI on every PR
that touches src/features/, before any change reaches a Databricks job.

Skeleton only: fill in once build_gold.py produces a real DataFrame to
test against (small fixture input, not a live cluster).
"""

import pandas as pd


def test_rolling_stats_exclude_current_game():
    """rolling_ppg_N for a game must never include that game's own points."""
    # Arrange: a small fixture of team_game_logs for one team across
    # a handful of consecutive games with known point totals.
    # Act: run the same rolling-feature function used in src/features/.
    # Assert: rolling_ppg_5 on game N equals the mean of games N-5..N-1,
    # not N-4..N.
    raise NotImplementedError("wire up once build_gold.py exists")


def test_feature_date_precedes_game_date():
    """Every row's feature values must derive only from data dated before game_date."""
    raise NotImplementedError("wire up once build_gold.py exists")
