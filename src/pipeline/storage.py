"""Local Parquet storage, plus an upload-only mirror to S3.

The local folder is the working copy. S3 receives new and changed files and
is never deleted from, so the AWS key needs only s3:PutObject.
"""

import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd

MANIFEST = ".s3_manifest.json"
FETCHED_AT = "_fetched_at"


def _same_rows(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True if both hold the same rows; the API returns them in varying order."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    hashes = [pd.util.hash_pandas_object(df, index=False).sort_values() for df in (a, b)]
    return bool((hashes[0].to_numpy() == hashes[1].to_numpy()).all())


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, name: str) -> Path:
        return self.root / name

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def write_bytes(self, name: str, payload: bytes) -> None:
        """Write to a temp file, then rename, so a crash can't leave half a file."""
        target = self.path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, target)

    def write(self, name: str, df: pd.DataFrame) -> None:
        self.write_bytes(f"{name}.parquet", df.to_parquet(index=False))

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(f"{name}.parquet"))

    def has(self, name: str) -> bool:
        return self.exists(f"{name}.parquet")


    def snapshots(self, dataset: str) -> list[str]:
        """Snapshot names, oldest first. Names are UTC timestamps, so they sort."""
        folder = self.path(dataset)
        return [f"{dataset}/{p.stem}" for p in sorted(folder.glob("*.parquet"))]

    def add_snapshot(self, dataset: str, df: pd.DataFrame, fetched_at: pd.Timestamp) -> bool:
        """Keep a download as its own file, never replacing an earlier one, so
        what was known at any moment can be rebuilt. Skipped if nothing changed
        since the last snapshot."""
        # Saving can change column types (the API sends some integers as generic
        # objects), so compare the download in the form it would be stored.
        df = pd.read_parquet(io.BytesIO(df.to_parquet(index=False)))
        latest = self.latest(dataset)
        if latest is not None and _same_rows(df, latest.drop(columns=FETCHED_AT)):
            return False
        name = f"{dataset}/{fetched_at.tz_convert('UTC').strftime('%Y%m%dT%H%M%S%fZ')}"
        if self.has(name):
            raise FileExistsError(name)
        self.write(name, df.assign(**{FETCHED_AT: fetched_at}))
        return True

    def latest(self, dataset: str) -> pd.DataFrame | None:
        names = self.snapshots(dataset)
        return self.read(names[-1]) if names else None


def sync_to_s3(store: Store, bucket: str, prefix: str = "", client=None) -> list[str]:
    """Upload files whose content changed since the last sync."""
    if client is None:
        import boto3

        client = boto3.client("s3")

    manifest_path = store.path(MANIFEST)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    uploaded = []
    try:
        for path in sorted(store.root.rglob("*")):
            name = path.relative_to(store.root).as_posix()
            if not path.is_file() or path.name.startswith(".") or path.suffix == ".tmp":
                continue
            key = f"{prefix.strip('/')}/{name}".lstrip("/")
            target = f"{bucket}/{key}"
            body = path.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            if manifest.get(target) == digest:
                continue
            client.put_object(Bucket=bucket, Key=key, Body=body)
            manifest[target] = digest
            uploaded.append(key)
    finally:
        if uploaded:
            store.write_bytes(MANIFEST, json.dumps(manifest, indent=1).encode())
    return uploaded
