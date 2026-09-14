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

All 7 phases in PLAN.md section 9 are implemented and covered by tests
(`pytest tests/ -q`, 43 passing). What's *not* done yet, since it requires
an actual AWS account and Databricks workspace: Phase 0 (workspace/Unity
Catalog/AWS Budget setup) and running the pipeline against a live cluster
— the code has been validated locally with pandas/sklearn/xgboost against
synthetic multi-season data, not yet against real `nba_api` data on
Databricks.

## Repo layout

- `sql/` — Unity Catalog + Delta table DDL (bronze/silver/gold schemas)
- `databricks.yml` — Databricks Asset Bundle: two job graphs, a daily one
  (ingest → silver → gold → score) and a weekly retrain (ingest → silver
  → gold → train baseline/XGBoost), each with retries, its own schedule,
  and failure alerting
- `conf/` — per-environment (dev/prod) Unity Catalog naming
- `src/ingestion/` — nba_api extraction (teams/rosters/game logs/upcoming
  schedule) → bronze, with rate limiting and retry-with-backoff
- `src/transform/` — bronze → silver: cleaning, typing, natural-key dedupe
- `src/features/` — silver → gold: rolling stats, Elo, leakage-safe
  features + the mandatory no-leakage test
- `src/modeling/` — dataset assembly, time-based split, logistic
  regression + XGBoost training (MLflow-logged), Unity Catalog Model
  Registry promotion, and batch inference for upcoming matchups
- `src/quality/` — row-count/null/uniqueness gates run before every
  bronze→silver and silver→gold write
- `jobs/` — see `jobs/README.md` (task graph lives in `databricks.yml`)
- `tests/` — pytest, run locally and in CI (`.github/workflows/ci.yml`)
  without a live cluster
- `notebooks/` — exploratory only, no production logic

## Running tests locally

```
pip install -r requirements-dev.txt
pytest tests/ -q
ruff check .
```
