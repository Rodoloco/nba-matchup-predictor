# Running on the home server

A container starts, does one run and exits. Cron starts it. Working files stay
in `~/nba-data`; S3 gets a copy. Nothing listens on a port.

## 1. Install

```bash
git clone https://github.com/Rodoloco/nba-matchup-predictor ~/nba-matchup-predictor
cd ~/nba-matchup-predictor
docker build -t nba-predictor .
mkdir -p ~/nba-data
install -m 600 /dev/null ~/.nba.env
```

The container runs as user 1000. If `id -u` prints something else, change
`USER` in the Dockerfile before building.

## 2. S3 (optional, can be added later)

Create a new private bucket with versioning on, and a new IAM user with only
this policy. Don't reuse the backup bucket or key.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": "s3:PutObject", "Resource": "arn:aws:s3:::YOUR-BUCKET/*"}
  ]
}
```

Files are replaced daily, so add a lifecycle rule that expires noncurrent
versions after 30 days. Then edit `~/.nba.env` yourself:

```
NBA_S3_BUCKET=YOUR-BUCKET
AWS_DEFAULT_REGION=us-east-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
NBA_FAILURE_WEBHOOK=...
```

`NBA_FAILURE_WEBHOOK` is optional: a Home Assistant webhook automation URL,
which receives `{"message": "..."}` when a run fails. Leave out unused lines.

### Website file

The Spurs page reads `spurs.json` from its own bucket, so nothing else is ever
public. When the page is ready, create a second bucket whose policy allows
public `s3:GetObject` on `spurs.json` only, let the same IAM user
`s3:PutObject` that one file, and set `NBA_PUBLIC_BUCKET`. Until then the file
is only written locally.

## 3. First run

Downloads every season and trains the first model:

```bash
docker run --rm --env-file ~/.nba.env -v ~/nba-data:/data nba-predictor retrain
```

## 4. Schedule

`crontab -e`, with times in the server's timezone. Run daily after the last
West Coast games finish and before the first tip-off (as early as noon Eastern).

```
0 8 * * 1-6 docker run --rm --env-file $HOME/.nba.env -v $HOME/nba-data:/data nba-predictor daily >> $HOME/nba-data/run.log 2>&1
0 8 * * 0 docker run --rm --env-file $HOME/.nba.env -v $HOME/nba-data:/data nba-predictor retrain >> $HOME/nba-data/run.log 2>&1
```

### Injury trial

Rebuild the image and the next run starts the trial by itself. That first run
also downloads about 700 past injury reports, which takes 10 to 20 minutes and
about 50 MB, after the normal predictions are saved and published. If it is cut
short, the next run picks up where it stopped. With `NBA_S3_BUCKET` set, the
reports are copied there too. They are never sent to `NBA_PUBLIC_BUCKET`.

To see how it is doing: `grep "Injury trial so far" ~/nba-data/run.log | tail -1`

## Files

| Path | Contents |
|---|---|
| `bronze/` | Every API download as its own UTC-timestamped file, never overwritten |
| `silver/team_game_logs.parquet` | Cleaned games |
| `silver/team_box_scores.parquet`, `silver/player_box_scores.parquet` | Full stat lines for recaps |
| `gold/predictions.parquet` | One prediction per game per day |
| `gold/prediction_results.parquet` | Last prediction before each game, with the result |
| `publish/spurs.json` | The one file the website reads |
| `bronze/injury_reports/` | Injury trial: one report PDF per game date |
| `silver/injury_reports.parquet` | Injury trial: every listed player |
| `gold/injury_trial.parquet` | Injury trial: both models' predictions for the same games |
| `gold/injury_trial_results.parquet` | Injury trial: the same, with who won |
| `models/injury_trial.joblib` | Injury trial: model in use |
| `models/current.joblib` | Model in use |
| `models/history/` | Every trained model and its scores |
