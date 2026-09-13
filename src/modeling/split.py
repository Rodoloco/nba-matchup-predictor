"""Time-based train/validation/test split (PLAN.md section 4, point 1).

Never random-shuffle games across a season boundary -- a model that
"predicts" a January game using February data isn't predicting anything.
Season boundaries are derived from game_date (NBA seasons start in
October) rather than requiring a season column on the model frame, so
this only needs game_date.
"""

import pandas as pd


def season_start_year(game_date: pd.Series) -> pd.Series:
    """NBA seasons start in October; a June game belongs to the season
    that started the previous October."""
    original_index = game_date.index if isinstance(game_date, pd.Series) else None
    dt_index = pd.DatetimeIndex(pd.to_datetime(game_date))
    return pd.Series(dt_index.year - (dt_index.month < 8).astype(int), index=original_index)


def time_based_split(
    df: pd.DataFrame, test_season_start_year: int, date_col: str = "game_date"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train: seasons strictly before test_season_start_year - 0, i.e. the
    3 seasons ending the year before the test season (N-3..N-1).
    val: first half of the test season (by median game_date within it).
    test: second half of the test season.
    """
    season = season_start_year(df[date_col])
    train_seasons = range(test_season_start_year - 3, test_season_start_year)

    train = df[season.isin(train_seasons)]

    test_season_rows = df[season == test_season_start_year]
    if test_season_rows.empty:
        return train.reset_index(drop=True), test_season_rows, test_season_rows

    cutoff = test_season_rows[date_col].median()
    val = test_season_rows[test_season_rows[date_col] <= cutoff]
    test = test_season_rows[test_season_rows[date_col] > cutoff]

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
