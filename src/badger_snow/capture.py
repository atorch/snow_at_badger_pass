#!/usr/bin/env python3
"""Save the current Badger Pass webcam frame, if it is new.

The webcam host only serves the latest frame, so any frame we do not save is gone.
This file is deliberately standalone (standard library only, Python 3.8+): the
installer copies it out of the repo so that switching branches cannot break capture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

URL = "https://pixelcaster.com/aramark/yosemite-ski.jpg"
# Generic on purpose: no personal or project details go to the webcam host.
USER_AGENT = "webcam-capture/1.0"
DEFAULT_DIR = Path.home() / ".local/share/badger-snow/frames"
MIN_JPEG_BYTES = 5_000
GB = 1024**3


class CaptureError(Exception):
    """The frame could not be saved."""


def check_disk(root: Path, min_free_gb: float, max_total_gb: float) -> None:
    free = shutil.disk_usage(root).free / GB
    if free < min_free_gb:
        raise CaptureError(f"only {free:.1f} GB free, need {min_free_gb} GB")
    total = sum(p.stat().st_size for p in root.rglob("*.jpg")) / GB
    if total > max_total_gb:
        raise CaptureError(f"frames already use {total:.1f} GB, limit is {max_total_gb} GB")


def is_complete_jpeg(body: bytes) -> bool:
    """Reject error pages and frames cut off mid-upload."""
    return (
        len(body) >= MIN_JPEG_BYTES
        and body.startswith(b"\xff\xd8")
        and body.rstrip(b"\x00\r\n").endswith(b"\xff\xd9")
    )


def write_atomic(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def capture(
    root: Path,
    url: str = URL,
    min_free_gb: float = 10.0,
    max_total_gb: float = 5.0,
    timeout: float = 30.0,
) -> Path | None:
    """Return the path of the saved frame, or None if the frame has not changed."""
    root.mkdir(parents=True, exist_ok=True)
    check_disk(root, min_free_gb, max_total_gb)

    state_path = root / "state.json"
    state = load_state(state_path)
    headers = {"User-Agent": USER_AGENT}
    if state.get("etag"):
        headers["If-None-Match"] = state["etag"]
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=timeout
        ) as response:
            body = response.read()
            etag = response.headers.get("ETag")
            last_modified = response.headers.get("Last-Modified")
    except urllib.error.HTTPError as error:
        if error.code == 304:
            return None
        raise CaptureError(f"HTTP {error.code} from {url}") from error
    except OSError as error:  # includes URLError, timeouts and dropped connections
        raise CaptureError(f"could not fetch {url}: {error}") from error

    if not is_complete_jpeg(body):
        raise CaptureError(f"response is not a complete JPEG ({len(body)} bytes)")
    digest = hashlib.sha256(body).hexdigest()
    if digest == state.get("sha256"):
        return None

    # The server's Last-Modified tracks the time stamped on the image to within a minute.
    if last_modified:
        taken = parsedate_to_datetime(last_modified).astimezone(timezone.utc)
    else:
        taken = datetime.now(timezone.utc)
    path = root / taken.strftime("%Y/%m/%d/%Y%m%dT%H%M%SZ.jpg")
    write_atomic(path, body)
    write_atomic(state_path, json.dumps({"etag": etag, "sha256": digest}).encode())
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="default: %(default)s")
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--max-total-gb", type=float, default=5.0)
    args = parser.parse_args(argv)
    try:
        path = capture(args.dir, min_free_gb=args.min_free_gb, max_total_gb=args.max_total_gb)
    except CaptureError as error:
        print(f"capture failed: {error}", file=sys.stderr)
        return 1
    print(path or "frame unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
