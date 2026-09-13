# NBA Matchup Predictor (Databricks on AWS)

League-wide NBA data pipeline and ML model predicting matchup winners,
built on Databricks (AWS) with Delta Lake, Unity Catalog, and MLflow.

Sibling project to [GoSpursGo](https://github.com/Rodoloco/GoSpursGo),
which stays focused on the single-team Spurs dashboard. This repo takes
the same ETL design (idempotent upserts, polite rate-limited extraction,
snake_case/typed transforms) and extends it to all 30 teams plus a
prediction layer.

See [PLAN.md](./PLAN.md) for the full architecture, data model, modeling
approach, cost controls, and phased roadmap — start there.

## Status

Draft / not yet implemented. See PLAN.md section 9 for the phase-by-phase
build order.

## Repo layout

- `sql/` — Unity Catalog + Delta table DDL
- `databricks.yml` — Databricks Asset Bundle (deploy-as-code)
- `conf/` — per-environment (dev/prod) configuration
- `src/ingestion/` — nba_api extraction → bronze
- `src/transform/` — bronze → silver
- `src/features/` — silver → gold (feature engineering, leakage-safe)
- `src/modeling/` — training, MLflow tracking, batch inference
- `jobs/` — Databricks Workflow task graph definitions
- `tests/` — pytest, run locally and in CI without a live cluster
- `notebooks/` — exploratory only, no production logic
