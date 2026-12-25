"""Local Parquet storage, plus an upload-only mirror to S3.

The local folder is the working copy. S3 receives new and changed files and
is never deleted from, so the AWS key needs only s3:PutObject.
"""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

MANIFEST = ".s3_manifest.json"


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
