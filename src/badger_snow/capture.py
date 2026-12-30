#!/usr/bin/env python3
"""Save the current Badger Pass webcam frame, if it is new.

The webcam host only serves the latest frame, so any frame we do not save is gone.
This file is deliberately standalone (standard library only, Python 3.8+): the
installer copies it out of the repo so that switching branches cannot break capture.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import sys
import time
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
ATTEMPTS = 3
RETRY_SECONDS = 20
GB = 1024**3


class CaptureError(Exception):
    """The frame could not be saved."""


class TemporaryError(CaptureError):
    """Trying again shortly may work, for example while Wi-Fi reconnects after sleep."""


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
    with tmp.open("wb") as file:
        file.write(body)
        file.flush()
        os.fsync(file.fileno())  # otherwise a power cut can leave an empty file behind
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def time_taken(last_modified: str | None) -> datetime:
    """When the frame was taken, in UTC.

    The server's Last-Modified matches the time stamped on the image to within a minute.
    """
    try:
        return parsedate_to_datetime(last_modified).astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):  # missing or malformed
        return datetime.now(timezone.utc)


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
        raise TemporaryError(f"HTTP {error.code} from {url}") from error
    except (OSError, http.client.HTTPException) as error:  # offline, timeout, cut short
        raise TemporaryError(f"could not fetch {url}: {error}") from error

    if not is_complete_jpeg(body):
        raise TemporaryError(f"response is not a complete JPEG ({len(body)} bytes)")
    digest = hashlib.sha256(body).hexdigest()
    new_state = json.dumps({"etag": etag, "sha256": digest}).encode()
    if digest == state.get("sha256"):
        write_atomic(state_path, new_state)  # the ETag may have changed
        return None

    path = root / time_taken(last_modified).strftime("%Y/%m/%d/%Y%m%dT%H%M%SZ.jpg")
    if path.exists() and path.read_bytes() != body:
        path = path.with_name(f"{path.stem}-{digest[:8]}.jpg")
    write_atomic(path, body)
    write_atomic(state_path, new_state)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="default: %(default)s")
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--max-total-gb", type=float, default=5.0)
    args = parser.parse_args(argv)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            path = capture(args.dir, min_free_gb=args.min_free_gb, max_total_gb=args.max_total_gb)
        except CaptureError as error:
            print(f"capture failed: {error}", file=sys.stderr)
            if not isinstance(error, TemporaryError) or attempt == ATTEMPTS:
                return 1
            time.sleep(RETRY_SECONDS)
        else:
            print(path or "frame unchanged")
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
