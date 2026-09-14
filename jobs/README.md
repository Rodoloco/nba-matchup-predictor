# jobs

The job's task graph (ingest -> silver -> gold -> train/score) ended up
defined inline in `databricks.yml`'s `resources.jobs.nba_pipeline_job`
rather than as a separate file here -- Databricks Asset Bundles support
either, and inline kept the six-task graph, retry config, and cluster
definition next to each other instead of split across two files for a
graph this size. This directory is kept as a placeholder in case the
graph grows enough to warrant splitting it out.
