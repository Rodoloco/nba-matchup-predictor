"""Command line entrypoint, run by cron.

    python -m src.pipeline.cli daily     # download, clean, predict
    python -m src.pipeline.cli retrain   # download, clean, train, predict

The first retrain also downloads the past seasons.

Settings (environment variables):
    NBA_DATA_DIR            where files are kept (default ./data)
    NBA_S3_BUCKET           optional; mirror files to this bucket
    NBA_S3_PREFIX           optional; folder inside the bucket
    NBA_PUBLIC_BUCKET       optional; public bucket for the website's spurs.json
    NBA_FAILURE_WEBHOOK     optional; URL to POST to when a run fails
"""

import argparse
import fcntl
import json
import os
import sys
import traceback
import urllib.request

import pandas as pd

from src.pipeline import injury_trial, models, publish, steps
from src.pipeline.seasons import current_season_start_year, today_eastern
from src.pipeline.storage import Store, sync_to_s3


def run(command: str, store: Store) -> None:
    today = today_eastern()
    steps.ingest(store, today)
    steps.build_silver(store, today)

    if command == "retrain":
        version = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        info = models.train(
            store, models.build_gold(store), current_season_start_year(today), version
        )
        print(json.dumps(info, indent=2))

    print(f"Predictions saved: {len(steps.score(store, today))}")
    accuracy = steps.track_accuracy(store)
    if accuracy:
        print("Track record:", json.dumps(accuracy))

    # After the predictions are saved, so a box score problem can't block them.
    steps.ingest_players(store, today)
    print("Box scores:", json.dumps(steps.build_box_scores(store, today)))
    size = publish.publish(store, os.environ.get("NBA_PUBLIC_BUCKET"))
    print(f"Website file: {size / 1024:.0f} KB")

    # Last and on its own: the trial must never affect the run or the website.
    try:
        injury_trial.run(store, today, retrain=command == "retrain")
    except Exception as exc:
        traceback.print_exc()
        notify_failure("injury trial", exc)

    if bucket := os.environ.get("NBA_S3_BUCKET"):
        uploaded = sync_to_s3(store, bucket, os.environ.get("NBA_S3_PREFIX", ""))
        print(f"Uploaded {len(uploaded)} files to S3")


def notify_failure(command: str, error: Exception) -> None:
    url = os.environ.get("NBA_FAILURE_WEBHOOK")
    if not url:
        return
    body = json.dumps({"message": f"NBA {command} run failed: {type(error).__name__}"}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except Exception as exc:
        print(f"Could not send the failure alert: {type(exc).__name__}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NBA matchup predictor pipeline")
    parser.add_argument("command", choices=["daily", "retrain"])
    command = parser.parse_args(argv).command

    store = Store(os.environ.get("NBA_DATA_DIR", "data"))
    store.root.mkdir(parents=True, exist_ok=True)
    try:
        with open(store.path(".lock"), "w") as lock:
            # Wait for an overlapping run rather than writing the same files.
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(command, store)
    except Exception as exc:
        traceback.print_exc()
        notify_failure(command, exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
