# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/ingestion -> files
del _sys, _nb
"""Bronze ingestion entrypoint -- referenced by databricks.yml's
ingest_all_teams task in both the nba_daily_pipeline and nba_weekly_retrain
jobs. Landed as-is, one Delta table per nba_api
endpoint, tagged with _ingest_date. Bronze is append-only across days (the
audit trail), but idempotent within a day: re-running the same day first
deletes that day's rows before re-inserting, so retries never duplicate.

Runs on a Databricks job cluster (spark and dbutils are provided by the
runtime); not importable/runnable outside Databricks.
"""

from datetime import date

from pyspark.sql.functions import lit

from src.ingestion.extract import (
    extract_player_game_logs,
    extract_rosters,
    extract_team_game_logs,
    extract_teams,
    extract_upcoming_games,
)

CURRENT_SEASON = "2025-26"
INGEST_DATE = date.today().isoformat()


def _land(df, catalog: str, table: str):
    full_table = f"{catalog}.bronze.{table}"
    spark_df = spark.createDataFrame(df.astype(str))  # noqa: F821 (Databricks-provided)
    spark_df = spark_df.withColumn("_ingest_date", lit(INGEST_DATE))

    table_exists = spark.catalog.tableExists(full_table)  # noqa: F821
    if table_exists:
        spark.sql(  # noqa: F821
            f"DELETE FROM {full_table} WHERE _ingest_date = '{INGEST_DATE}'"
        )
    spark_df.write.format("delta").mode("append").saveAsTable(full_table)


def main():
    catalog = dbutils.widgets.get("catalog")  # noqa: F821 (Databricks-provided)

    _land(extract_teams(), catalog, "teams")
    _land(extract_rosters(CURRENT_SEASON), catalog, "rosters")
    _land(extract_team_game_logs(CURRENT_SEASON), catalog, "team_game_logs")
    _land(extract_player_game_logs(CURRENT_SEASON), catalog, "player_game_logs")
    _land(extract_upcoming_games(), catalog, "upcoming_games")


if __name__ == "__main__":
    main()
