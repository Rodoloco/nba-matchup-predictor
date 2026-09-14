# jobs

The two job graphs (`nba_daily_pipeline`: ingest -> silver -> gold ->
score; `nba_weekly_retrain`: ingest -> silver -> gold -> train) ended up
defined inline in `databricks.yml`'s `resources.jobs` rather than as
separate files here -- Databricks Asset Bundles support either, and
inline kept each graph, its retry config, and its cluster definition
next to each other instead of split across files for graphs this size.
This directory is kept as a placeholder in case the graphs grow enough
to warrant splitting them out.
