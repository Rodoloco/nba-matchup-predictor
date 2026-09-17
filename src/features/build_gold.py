# Databricks notebook source
import sys as _sys
_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_sys.path.insert(0, "/Workspace" + "/".join(_nb.split("/")[:-3]))  # files/src/features -> files
del _sys, _nb
"""Gold build entrypoint -- referenced by databricks.yml's build_gold_features
task in both the nba_daily_pipeline and nba_weekly_retrain jobs. Reads
silver.team_game_logs, computes
matchup_features and matchup_labels (see src/features/engineer.py), and
upserts into gold Delta tables on each table's natural key.

Runs on a Databricks job cluster (spark and dbutils are provided by the
runtime); not importable/runnable outside Databricks.
"""

from delta.tables import DeltaTable

from src.features.engineer import build_matchup_features, build_matchup_labels
from src.quality.checks import assert_min_row_count, assert_no_nulls, assert_unique_key


def _merge(pdf, catalog: str, table: str, keys: list[str]):
    full_table = f"{catalog}.gold.{table}"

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

    team_game_logs = spark.table(  # noqa: F821
        f"{catalog}.silver.team_game_logs"
    ).toPandas()

    features_pdf = build_matchup_features(team_game_logs)
    _merge(features_pdf, catalog, "matchup_features", ["game_id", "team_id"])

    labels_pdf = build_matchup_labels(team_game_logs)
    _merge(labels_pdf, catalog, "matchup_labels", ["game_id"])


if __name__ == "__main__":
    main()
