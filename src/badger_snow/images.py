"""Find captured frames, pair them with depth labels, and prepare them for a model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image, ImageStat

PARK_TIME = ZoneInfo("America/Los_Angeles")

# The banner with the date and time fills the top 34 of 1086 rows. It must go, or a model
# could read the date instead of looking at the snow. The margin covers JPEG smearing.
BANNER_FRACTION = 48 / 1086
MODEL_SIZE = (640, 346)  # width, height; keeps the shape of the frame below the banner
# Mean brightness from 0 to 255. Not yet checked against real night frames.
MIN_BRIGHTNESS = 40.0


def find_frames(root: Path) -> pd.DataFrame:
    """List frames in time order with columns path, taken (UTC) and date (in the park)."""
    paths = sorted(root.rglob("*.jpg"))
    # Names look like 20261230T165246Z.jpg, or 20261230T165246Z-1a2b3c4d.jpg after a clash.
    stamps = [path.stem.split("-")[0] for path in paths]
    taken = pd.to_datetime(pd.Series(stamps, dtype=str), format="%Y%m%dT%H%M%SZ", utc=True)
    return pd.DataFrame(
        {
            "path": paths,
            "taken": taken,
            "date": taken.dt.tz_convert(PARK_TIME).dt.normalize().dt.tz_localize(None),
        }
    )


def load_image(path: Path) -> Image.Image:
    """Load a frame without its banner, at the size the model uses."""
    with Image.open(path) as image:
        top = round(BANNER_FRACTION * image.height)
        cropped = image.convert("RGB").crop((0, top, image.width, image.height))
    return cropped.resize(MODEL_SIZE, Image.Resampling.BILINEAR)


def is_dark(path: Path) -> bool:
    with Image.open(path) as image:
        image.draft("L", (image.width // 8, image.height // 8))  # a fast, reduced decode
        top = round(BANNER_FRACTION * image.height)
        gray = image.convert("L").crop((0, top, image.width, image.height))
    return ImageStat.Stat(gray).mean[0] < MIN_BRIGHTNESS


def load_dataset(
    frames_dir: Path, daily: pd.DataFrame
) -> tuple[pd.DataFrame, Iterator[Image.Image], np.ndarray]:
    """Return usable frames, their pictures, and low, median and high depth for each.

    Pictures are loaded as they are used, because a whole season does not fit in memory.
    """
    frames = find_frames(frames_dir)
    frames = frames[frames["date"].isin(daily.index)]
    dark = np.array([is_dark(path) for path in frames["path"]], dtype=bool)
    frames = frames[~dark].reset_index(drop=True)
    labels = daily.loc[frames["date"], ["low_in", "median_in", "high_in"]].to_numpy(float)
    return frames, map(load_image, frames["path"]), labels
