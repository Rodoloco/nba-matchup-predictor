"""Row-count and null data quality gates between bronze->silver and
silver->gold (PLAN.md section 7): a job should fail loudly, not silently
load garbage. Plain assertions since this project doesn't use Delta Live
Tables -- called right before each merge/write in build_silver.py,
build_gold.py, and score.py so a bad transform stops the pipeline before
it lands, not after.
"""

import pandas as pd


class DataQualityError(ValueError):
    pass


def assert_min_row_count(df: pd.DataFrame, min_rows: int, table: str) -> None:
    if len(df) < min_rows:
        raise DataQualityError(
            f"{table}: expected at least {min_rows} rows, got {len(df)}"
        )


def assert_no_nulls(df: pd.DataFrame, columns: list[str], table: str) -> None:
    null_counts = df[columns].isna().sum()
    bad = null_counts[null_counts > 0]
    if not bad.empty:
        raise DataQualityError(
            f"{table}: unexpected nulls in required columns: {bad.to_dict()}"
        )


def assert_unique_key(df: pd.DataFrame, keys: list[str], table: str) -> None:
    dupe_count = int(df.duplicated(subset=keys).sum())
    if dupe_count > 0:
        raise DataQualityError(
            f"{table}: {dupe_count} duplicate rows on natural key {keys}"
        )
