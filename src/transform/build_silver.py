# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/transform -> files
del _sys, _nb
"""Silver build entrypoint -- referenced by databricks.yml's build_silver
task in both the nba_daily_pipeline and nba_weekly_retrain jobs. Reads
today's bronze tables, applies the pure
pandas transforms in clean.py, and upserts into silver Delta tables on
each table's natural key so re-runs never duplicate rows.

teams/rosters are small dimension tables refreshed by full overwrite;
team_game_logs/player_game_logs grow game-by-game and are merged.

Runs on a Databricks job cluster (spark and dbutils are provided by the
runtime); not importable/runnable outside Databricks.
"""

from delta.tables import DeltaTable

from src.quality.checks import assert_min_row_count, assert_no_nulls, assert_unique_key
from src.transform.clean import (
    clean_player_game_logs,
    clean_rosters,
    clean_team_game_logs,
    clean_teams,
    clean_upcoming_games,
)

CURRENT_SEASON = "2025-26"


def _merge(pdf, catalog: str, table: str, keys: list[str]):
    full_table = f"{catalog}.silver.{table}"

    assert_min_row_count(pdf, min_rows=1, table=full_table)
    assert_no_nulls(pdf, columns=keys, table=full_table)
    assert_unique_key(pdf, keys=keys, table=full_table)

    spark_df = spark.createDataFrame(pdf)  # noqa: F821 (Databricks-provided)

    if not spark.catalog.tableExists(full_table):  # noqa: F821
        spark_df.write.format("delta").saveAsTable(full_table)
        return

    target = DeltaTable.forName(spark, full_table)  # noqa: F821
    condition = " AND ".join(f"target.{k} = source.{k}" for k in keys)
    (
        target.alias("target")
        .merge(spark_df.alias("source"), condition)
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


def main():
    catalog = dbutils.widgets.get("catalog")  # noqa: F821 (Databricks-provided)

    bronze_teams = spark.table(f"{catalog}.bronze.teams").toPandas()  # noqa: F821
    silver_teams_pdf = clean_teams(bronze_teams)
    _merge(silver_teams_pdf, catalog, "teams", ["id"])

    bronze_rosters = spark.table(f"{catalog}.bronze.rosters").toPandas()  # noqa: F821
    silver_rosters_pdf = clean_rosters(bronze_rosters, CURRENT_SEASON)
    _merge(silver_rosters_pdf, catalog, "rosters", ["team_id", "season", "player_id"])

    bronze_team_game_logs = spark.table(  # noqa: F821
        f"{catalog}.bronze.team_game_logs"
    ).toPandas()
    silver_team_game_logs_pdf = clean_team_game_logs(
        bronze_team_game_logs, silver_teams_pdf
    )
    _merge(silver_team_game_logs_pdf, catalog, "team_game_logs", ["game_id", "team_id"])

    bronze_player_game_logs = spark.table(  # noqa: F821
        f"{catalog}.bronze.player_game_logs"
    ).toPandas()
    silver_player_game_logs_pdf = clean_player_game_logs(bronze_player_game_logs)
    _merge(
        silver_player_game_logs_pdf,
        catalog,
        "player_game_logs",
        ["game_id", "player_id"],
    )

    bronze_upcoming_games = spark.table(  # noqa: F821
        f"{catalog}.bronze.upcoming_games"
    ).toPandas()
    silver_upcoming_games_pdf = clean_upcoming_games(bronze_upcoming_games)
    if not silver_upcoming_games_pdf.empty:
        _merge(silver_upcoming_games_pdf, catalog, "upcoming_games", ["game_id"])


if __name__ == "__main__":
    main()
