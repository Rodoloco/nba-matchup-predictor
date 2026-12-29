# NBA Matchup Predictor

A Python data pipeline that loads seven seasons of NBA games, checks and
cleans them through bronze, silver and gold layers, predicts upcoming
matchups for all 30 teams, and grades each prediction against the result.

It runs as a Docker container started by cron on a home Linux server, with an
optional copy of the data in S3. It extends
[GoSpursGo](https://github.com/Rodoloco/GoSpursGo), a single-team ETL project
and dashboard, to the whole league.

```mermaid
flowchart LR
    A[NBA Stats API] -->|rate limits, retries| B[(Bronze<br/>raw downloads)]
    B -->|clean, dedupe, validate| C[(Silver<br/>games)]
    C -->|weekly| D[(Gold<br/>features)]
    D --> E[Train and compare models]
    E --> F[Predict next 7 days]
    C -->|daily| F
    F --> G[(Predictions)]
    C --> H[Grade against results]
    G --> H
    G -.-> S[(S3 copy)]
    G --> W[spurs.json<br/>for the website]
    H --> W
```

## Status

- Built and tested against live NBA data, from the 2020-21 season onward.
- 91 automated tests pass.
- Next: build the image on the home server and schedule it. The Docker image
  and the upload to a real S3 bucket have not been run yet.

## Results

Measured on December 24, 2026. The model was chosen on the 2025-26 season,
then tested on the current season, which played no part in training or in
choosing it.

| | Games | Accuracy | Log loss | Always picking the home team |
|---|---|---|---|---|
| 2025-26 (used to choose the model) | 1,209 | 68.4% | 0.601 | 55.3% |
| 2026-27 to date (test) | 435 | 63.4% | 0.637 | 49.9% |

Logistic regression beat XGBoost on 2025-26 (log loss 0.601 against 0.615).
Each weekly retrain compares them again.

## Injury trial

A second model, the live model plus the NBA's official injury report, predicts
each day's games beside the live one. It is not published: the website file
never reads it, and if it fails the daily run carries on.

It adds two numbers per team, for minutes and for points: the share of the
team's usual total that is listed as out, and how much of that is new compared
with its last 10 games. Every report used, past or present, is the last one
out by 9 AM Eastern, so training matches what is known at prediction time.

Tested before building it, training only on earlier seasons:

| | Games | Accuracy without | Accuracy with | Log loss without | Log loss with |
|---|---|---|---|---|---|
| 2024-25 | 1,210 | 66.5% | 67.3% | 0.610 | 0.600 |
| 2025-26 | 1,215 | 68.2% | 68.8% | 0.602 | 0.588 |
| 2026-27 to December 27 | 452 | 63.9% | 65.3% | 0.632 | 0.641 |

These used ESPN box scores, so they differ slightly from the results above.
The gain in log loss is clear for the two finished seasons and has not shown up
this season, which is why this is a trial. `run.log` prints the comparison
after every run as "Injury trial so far".

## Design decisions

- **Safe to re-run.** Cleaned files are replaced whole and predictions are keyed by
  game and day, so a second run never creates duplicates.
- **Backfill once, then refresh.** Past seasons download only if missing. The
  current season is worked out from the date and refreshed every run.
- **Keep every download.** Each one is a timestamped file that is never
  overwritten, so what was known at any moment can be rebuilt.
- **Fail before saving bad data.** A run stops if the API returns fewer games
  than are already stored, or if keys are missing or duplicated.
- **No peeking ahead.** Features use only earlier games. Tests check this, and
  check that live and historical features match for the same game.
- **Predictions are not rewritten after tip-off**, so the track record
  reflects what was really predicted.
- **Neutral-site games** (NBA Cup, overseas) list no home team. They count
  toward form and Elo without home advantage, and are left out of training.

## Why not Databricks?

This started as a Databricks project, and that version is still in the repo
(`databricks.yml`, `sql/`, and the `run_ingest.py`, `build_*.py`, `train*.py`
and `score.py` entrypoints). The whole dataset is about a megabyte, and the
workspace had trouble reaching the NBA API, so a small container was the
better fit. The transforms were already separate from the read and write code,
so both versions share them.

With far more data, or several teams sharing it, Spark, Delta tables and a
managed scheduler would be worth the cost. The Databricks jobs are not
maintained: they still have a hardcoded season and no backfill.

## Run it

Requires Python 3.12 or newer.

```bash
pip install -r requirements-server.txt
python -m src.pipeline.cli retrain   # first run: backfill, train, predict
python -m src.pipeline.cli daily     # after that: refresh, predict, grade
```

The injury trial also needs `pdftotext` (`poppler-utils` on Debian and Ubuntu,
`poppler` in Homebrew). The Docker image includes it.

Files go to `./data` unless `NBA_DATA_DIR` is set. See
[SERVER.md](./SERVER.md) for Docker, cron and S3 setup.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -q
```

## Repo layout

| Path | Contents |
|---|---|
| `src/pipeline/` | Current pipeline: command line, steps, models, storage, S3 copy, website file |
| `src/ingestion/` | NBA API calls with rate limiting and retries, injury report PDFs |
| `src/transform/` | Bronze to silver cleaning |
| `src/features/` | Rolling form, rest days, head-to-head, Elo, injuries |
| `src/modeling/` | Dataset assembly, evaluation, scoring features |
| `src/quality/` | Row count, null and uniqueness checks |
| `tests/` | Tests, including full pipeline runs with a fake API |
| `databricks.yml`, `sql/`, `conf/` | Original Databricks version |
| [`PLAN.md`](./PLAN.md) | Original design and how it changed |
