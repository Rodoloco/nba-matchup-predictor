# NBA Matchup Predictor — Project Plan

> **Update, December 2026: the project moved off Databricks.** It now runs as a
> Docker container on a home Linux server, stores Parquet files, and can copy
> them to S3. The rest of this document is the original Databricks plan, kept
> as a record of the design. See [README.md](./README.md) for the current
> version and [SERVER.md](./SERVER.md) for setup.
>
> | Original plan | Now |
> |---|---|
> | Databricks serverless jobs | Docker container started by cron |
> | Delta tables in Unity Catalog | Parquet files, with an optional S3 copy |
> | MLflow tracking and registry | Saved model files with their scores |
> | Train on N-3 to N-1, validate and test within season N | Choose on the last completed season, test on the current one |
> | XGBoost as the main model | Logistic regression and XGBoost compared weekly |
> | One hardcoded season | Season worked out from the date, with automatic backfill |
>
> **Kept:** the bronze, silver and gold layers, the feature set, the leakage
> rule, the data quality checks, and safe re-runs.
>
> **Next:** dated snapshots of each download, player box scores, and outside
> signals such as injuries, each stored with the time it was seen.

**Extends:** [GoSpursGo](https://github.com/Rodoloco/GoSpursGo) (existing Spurs-only ETL + Streamlit dashboard)
**Goal:** League-wide (30-team) data pipeline + ML model that predicts the winner of NBA matchups this season, built on Databricks (AWS), as a portfolio piece and hands-on Databricks learning project.
**Budget target:** < $100/month
**Status:** Phases 1-7 implemented and tested locally (pandas/sklearn/xgboost against synthetic data); Phase 0 (live Databricks/AWS setup) and a real-data run are still outstanding. See README.md's Status section.

---

## 1. Decisions locked in from planning discussion

| Decision | Choice | Why |
|---|---|---|
| Platform | Databricks on AWS | High-demand resume skill; native Python/Spark; MLflow built in; reuses your existing AWS account |
| Warehouse layer | Delta Lake (S3) + Unity Catalog | Standard Databricks lakehouse pattern, resume-relevant (governance, medallion architecture) |
| ML tracking | MLflow (built into Databricks) | Free, standard pairing with Databricks on resumes |
| Cost ceiling | ~$100/mo | Job clusters only (no always-on compute), single-node, autoterminate |
| Scope split | Keep `GoSpursGo` as-is (Spurs dashboard); build this as a **new, separate repo** | Different concern (league-wide ML pipeline vs. single-team dashboard); avoids scope creep in the existing project |

---

## 2. Architecture overview

Medallion architecture, orchestrated as a Databricks Workflow (Jobs), all tables governed by Unity Catalog.

```mermaid
flowchart LR
    subgraph Extract
        A[nba_api: box scores] -->|rate-limited, retry w/ backoff| B[Bronze: raw landing]
        A2[nba_api: scoreboard] -->|rate-limited, retry w/ backoff| B
    end
    subgraph Bronze
        B[(bronze.teams<br/>bronze.rosters<br/>bronze.team_game_logs<br/>bronze.player_game_logs<br/>bronze.upcoming_games)]
    end
    subgraph Silver
        C[(silver.teams<br/>silver.rosters<br/>silver.team_game_logs<br/>silver.player_game_logs<br/>silver.upcoming_games)]
    end
    subgraph Gold
        D[(gold.matchup_features)]
        E[(gold.matchup_labels)]
        J[(gold.predictions)]
    end
    F[MLflow: train + track]
    G[MLflow Model Registry]
    H[Batch inference job]

    B --> C
    C -->|feature engineering, leakage-safe| D
    C -->|game outcomes| E
    D --> F
    E --> F
    F --> G
    G --> H
    C -->|current team form, no result yet| H
    H --> J
```

- **Bronze**: raw API responses landed as-is (append-only), one column set per `nba_api` endpoint, minimal transformation. This is the audit trail — if anything downstream is wrong, bronze lets you reprocess without re-hitting the API. Includes both completed game logs (`leaguegamelog`) and the schedule for not-yet-played games (`scoreboardv2`) — two different endpoints, since a future game has no box score.
- **Silver**: cleaned, conformed, deduplicated — this is effectively today's `pipeline/transform.py` + `pipeline/load.py` logic, ported to Delta tables. Snake_case columns, typed dates, natural-key dedupe, home/away/opponent parsing — same design decisions the current repo already documents, just applied to all 30 teams instead of one.
- **Gold**: model-ready feature and label tables (see §4), plus `predictions` — batch inference's output, scored from `silver.upcoming_games` and each team's current form rather than from `matchup_features` (which only covers completed games). This is the only layer the ML code touches.

---

## 3. Data model

### Bronze / Silver (per-table, mirrors existing `pipeline/load.py` schema, generalized to all teams)

| Table | Grain | Primary key |
|---|---|---|
| `teams` | one row per team | `id` |
| `rosters` | player-team-season | `team_id, season, player_id` |
| `team_game_logs` | one row per team-game | `game_id, team_id` |
| `player_game_logs` | one row per player-game | `game_id, player_id` |
| `upcoming_games` | one row per scheduled-but-not-yet-played game | `game_id` |

`upcoming_games` (added in Phase 6) is schedule data pulled separately from
completed game logs — `nba_api`'s scoreboard endpoint, not `leaguegamelog` —
since a game that hasn't been played has no box score to land. It feeds
batch inference (below), not the gold feature/label tables, which only
ever cover completed games.

No schema change needed here — the existing SQLAlchemy models already describe league-wide entities, they've just only ever been loaded for SAS. Loading all 30 teams is a matter of running `pipeline.run --team <ABBR>` (or a modified loop) for every team, not a schema redesign.

### Gold: `gold.matchup_features`

One row per **(game_id, team_id)**, built entirely from information available *before that game tips off*:

| Feature | Description |
|---|---|
| `rolling_ppg_5`, `rolling_ppg_10` | Points/game over trailing 5/10 games, **excluding current game** |
| `rolling_oppg_5`, `rolling_oppg_10` | Opponent points allowed, trailing window |
| `rolling_net_rating_10` | Trailing net rating |
| `win_pct_season_to_date` | Win % strictly before this game |
| `win_streak` | Current streak entering the game (signed: + win streak, - loss streak) |
| `rest_days` | Days since team's previous game |
| `is_back_to_back` | Boolean, second game in a back-to-back |
| `is_home` | Home/away flag |
| `h2h_win_pct_last_3yr` | Historical head-to-head win % vs. this specific opponent, trailing 3 seasons |
| `elo_rating` | Simple Elo rating updated after each game (pre-game value used as feature) |

### Gold: `gold.matchup_labels`

| Field | Description |
|---|---|
| `game_id` | Join key |
| `home_team_id`, `away_team_id` | |
| `home_win` | 1/0 target |

### Gold: `gold.predictions`

Output of batch inference (Phase 6), one row per scored `upcoming_games`
row, re-scored daily as a game approaches:

| Field | Description |
|---|---|
| `game_id`, `game_date`, `home_team_id`, `away_team_id` | |
| `home_win_probability` | Model's predicted probability the home team wins |
| `predicted_home_win` | `home_win_probability >= 0.5` |
| `model_uri` | Which registered model/alias produced this prediction |
| `scored_at` | Timestamp of this scoring run |

**Leakage rule (non-negotiable):** every feature in `matchup_features` must be computable using only games strictly before `game_date`. No feature may be derived from full-season aggregates that include the target game, and no post-game box score stats (the actual game's points/rebounds/etc.) may leak into its own row's features. This is the single most common way sports-prediction side projects quietly cheat and get inflated accuracy — worth a unit test (see §7) that asserts this at build time, not just a design note.

---

## 4. Modeling approach

1. **Split strategy**: time-based, not random. Train on seasons N-3..N-1, validate on the first half of season N, test on the second half. Never shuffle games across the season boundary — a model that "predicts" a January game using February data isn't predicting anything.
2. **Baseline**: logistic regression on the feature set above. Cheap, interpretable, gives you a real accuracy/log-loss floor to beat.
3. **Iteration**: gradient-boosted trees — XGBoost was chosen over LightGBM (`src/modeling/train_xgboost.py`), both available in Databricks ML runtime — typically the strongest tabular-data performer for this kind of problem.
4. **Tracking**: every training run logged to MLflow (params, metrics, feature importance, the exact Delta table version used — Delta's time travel makes runs reproducible).
5. **Registry**: best model per season promoted to the Unity Catalog Model Registry (`Staging` → `Production` aliases), not just left in an experiment.
6. **Evaluation metrics**: accuracy, log-loss, and calibration (a well-calibrated 65% win probability should win ~65% of the time) — report all three, not just accuracy, since NBA home-court base rate (~58-60% historically) is a naive baseline accuracy is easy to beat without the model doing anything useful.

---

## 5. Orchestration

Two Databricks **Workflows (Jobs)**, per the retraining cadence below —
Databricks jobs can't depend on tasks in a different job, so ingest/
silver/gold are duplicated across both rather than shared:

```
nba_daily_pipeline (daily, 9am UTC):
  ingest_all_teams → build_silver → build_gold_features → score_upcoming_matchups

nba_weekly_retrain (weekly, Sunday 6am UTC):
  ingest_all_teams → build_silver → build_gold_features → train_baseline
                                                          → train_xgboost
```

- **Schedule**: daily scoring (games happen most nights in-season; a nightly run keeps predictions current using whatever model currently holds the Production alias); weekly retrain or re-promotion is the only thing that changes what Production points to.
- **Compute**: job cluster (spins up per run, autoterminates immediately after — never an all-purpose cluster left running). Single-node, smallest available instance type — this workload doesn't need distributed Spark.
- **Retraining cadence**: weekly full retrain, not every run — daily runs just refresh features and score upcoming matchups with the current registered model.
- **Failure handling**: task-level retries (2x) + a run-failure email/Slack alert. Don't let a silent failure quietly stop the season's data from updating.

---

## 6. Repo & code structure (this new repo)

```
nba-matchup-predictor/
├── PLAN.md                      # this file
├── README.md
├── databricks.yml                # Databricks Asset Bundle (deploy-as-code);
│                                  # defines both job graphs inline (see §5)
├── pyproject.toml                # ruff config
├── requirements-databricks.txt   # extra packages for the Databricks cluster
├── requirements-dev.txt          # packages for local/CI pytest+ruff
├── .github/workflows/
│   └── ci.yml                    # lint + pytest on every PR/push (see §7)
├── conf/
│   └── unity_catalog.yml         # catalog/schema names per environment (dev/prod)
├── sql/
│   └── unity_catalog_bootstrap.sql
├── src/
│   ├── ingestion/                # nba_api extraction -> bronze (extract.py, rate_limit.py, run_ingest.py)
│   ├── transform/                # bronze -> silver (clean.py, build_silver.py)
│   ├── features/                 # silver -> gold (engineer.py: rolling stats, Elo, leakage-safe joins; build_gold.py)
│   ├── modeling/                 # dataset.py, split.py, evaluate.py, train.py, train_xgboost.py,
│   │                              # registry.py, state.py, score.py, mlflow_utils.py
│   └── quality/                  # checks.py: row-count/null/uniqueness gates (see §7)
├── jobs/
│   └── README.md                  # explains why the task graphs live in databricks.yml, not here
├── tests/                        # one test file per src/ module above, runnable without
│                                  # a live Databricks cluster (small fixture DataFrames)
└── notebooks/                    # exploratory only — no production logic lives here
```

Kept as a **separate repo** from `GoSpursGo` rather than a branch/folder inside it, because the two projects have different audiences and lifecycles: `GoSpursGo` is a single-team dashboard demo, this is a league-wide ML pipeline. Cross-link the two READMEs so a visitor can find both.

---

## 7. Software & data engineering best practices checklist

- [x] **Deploy-as-code**: Databricks Asset Bundles (`databricks.yml`) define jobs/clusters — no manual click-ops in the workspace UI. Bundle is environment-parameterized (`dev` / `prod` targets → different Unity Catalog catalogs). *(code written; not yet deployed to a real workspace — Phase 0)*
- [ ] **Version control**: this repo synced via Databricks Repos (Git integration), so notebooks/jobs run from the same commit history as GitHub. *(requires a live Databricks workspace — Phase 0)*
- [x] **Testing**: pytest for transform/feature logic, runnable locally without a live Databricks cluster (use small fixture DataFrames). Leakage test (§3) is mandatory, not optional. *(45 tests passing, `tests/`)*
- [x] **CI**: GitHub Actions running lint (`ruff`) + pytest on every PR, before anything touches the Databricks bundle. *(written — `.github/workflows/ci.yml` — but currently disabled/renamed to `.disabled` at the user's request until ready to run against GitHub)*
- [x] **Data quality gates**: row-count and null checks between bronze→silver and silver→gold (Databricks' built-in Delta Live Tables expectations, or plain assertions if not using DLT) — a job should fail loudly, not silently load garbage. *(`src/quality/checks.py`, called before every bronze/silver/gold/predictions write)*
- [ ] **Secrets management**: no credentials in code; anything needed goes in a Databricks secret scope. *(true so far — `nba_api` needs no key — but there's no secret scope to configure until Phase 0 creates a workspace; matters once e.g. a Slack webhook is added)*
- [ ] **Environment separation**: `dev` catalog for iteration, `prod` catalog for the scheduled job — never developed against prod tables directly. *(catalog names are parameterized in code — `conf/unity_catalog.yml`, `databricks.yml` targets — but the actual dev/prod catalogs don't exist until Phase 0 creates them)*
- [x] **Idempotency**: preserved from the existing pipeline's design — merges/upserts on natural keys, safe to re-run any day without duplicating rows.
- [x] **Documentation**: this PLAN.md plus a README per `src/` subfolder explaining *why*, not just what (mirrors the existing GoSpursGo README's "Design decisions" section, which is a good model to follow).

---

## 8. Cost controls (target: < $100/month)

- Job clusters only, autotermination immediate on completion — never leave an all-purpose cluster idle.
- Single-node cluster, smallest instance type available (this data volume doesn't need more).
- Nightly job run is short (minutes, not hours) at this data scale — DBU cost stays small.
- Weekly retrain job is the heaviest single run — still single-node, bounded by season-to-date data size (thousands, not millions, of rows).
- S3 storage for Delta tables is the cheapest line item by far at this scale (pennies/month).
- Start on Databricks' free/trial tier to build familiarity before spending real AWS dollars.
- Set an **AWS Budget alert at $80** so you get a warning before hitting the ceiling, not after the invoice.

---

## 9. Phased roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Databricks workspace + Unity Catalog metastore set up on AWS; GitHub repo connected via Databricks Repos; AWS Budget alert configured | Not started (requires a live AWS/Databricks account) |
| 1 | Bronze ingestion job: all 30 teams landing in `bronze.*` (port `pipeline/extract.py`) | Done — `src/ingestion/` |
| 2 | Silver transform job (port `pipeline/transform.py` + `pipeline/load.py` logic to Delta) | Done — `src/transform/` |
| 3 | Gold feature + label tables, with leakage test passing in CI | Done — `src/features/`, leakage test in `tests/test_features_no_leakage.py` |
| 4 | Baseline logistic regression model, logged to MLflow, beats naive home-court baseline | Done — `src/modeling/train.py` |
| 5 | XGBoost/LightGBM iteration, best model promoted in Unity Catalog Model Registry | Done — `src/modeling/train_xgboost.py`, `src/modeling/registry.py` |
| 6 | Batch inference job scoring upcoming matchups; predictions table (optionally surfaced in a small dashboard) | Done — `src/modeling/score.py`, `src/modeling/state.py` |
| 7 | CI/CD, monitoring/alerting, docs polish for portfolio presentation | Done — `.github/workflows/ci.yml`, `src/quality/`, task retries in `databricks.yml` |

---

## 10. Open questions to resolve before/during Phase 0

1. **"This season's matchup winner"** — do you want predictions for every regular-season game as it's scheduled, or a specific set of head-to-head series? (As implemented: `src/modeling/score.py` scores every game in the next 7 days, re-scored daily as each game gets closer and team form updates — not a single score generated once the day before/of, as originally assumed here.)
2. `nba_api` rate limits at 30-team historical scale — initial backfill (multiple past seasons × 30 teams) will take a while under polite rate limiting; may be worth running the historical backfill once locally/in Fargate rather than as a Databricks job, then handing off to Databricks only for the ongoing daily incremental load.
3. Databricks free-trial account vs. a paid workspace from day one — recommend starting the trial in Phase 0 before committing AWS spend.
4. Do you want predictions surfaced anywhere public (e.g., added to your resume site) once the model's working, or is this GitHub-repo-only for now? Affects whether Phase 6 needs a lightweight serving layer.

---

## 11. Next steps

Once you're happy with this plan: start Phase 0 (Databricks workspace + Unity Catalog + AWS Budget alert), then implement Phase 1 by porting `pipeline/extract.py` to loop over all 30 teams into bronze tables.
