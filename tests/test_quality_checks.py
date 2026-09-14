import numpy as np
import pandas as pd
import pytest

from src.quality.checks import (
    DataQualityError,
    assert_min_row_count,
    assert_no_nulls,
    assert_unique_key,
)


def test_assert_min_row_count_passes_when_enough_rows():
    df = pd.DataFrame({"a": [1, 2]})
    assert_min_row_count(df, min_rows=1, table="t")  # no raise


def test_assert_min_row_count_raises_when_empty():
    df = pd.DataFrame({"a": []})
    with pytest.raises(DataQualityError):
        assert_min_row_count(df, min_rows=1, table="t")


def test_assert_no_nulls_raises_on_null_in_required_column():
    df = pd.DataFrame({"id": [1, np.nan, 3]})
    with pytest.raises(DataQualityError):
        assert_no_nulls(df, columns=["id"], table="t")


def test_assert_no_nulls_ignores_nulls_outside_required_columns():
    df = pd.DataFrame({"id": [1, 2], "optional_feature": [np.nan, 1.0]})
    assert_no_nulls(df, columns=["id"], table="t")  # no raise


def test_assert_unique_key_raises_on_duplicates():
    df = pd.DataFrame({"game_id": ["G0", "G0"], "team_id": [1, 1]})
    with pytest.raises(DataQualityError):
        assert_unique_key(df, keys=["game_id", "team_id"], table="t")


def test_assert_unique_key_passes_when_unique():
    df = pd.DataFrame({"game_id": ["G0", "G0"], "team_id": [1, 2]})
    assert_unique_key(df, keys=["game_id", "team_id"], table="t")  # no raise
