"""Draw simple webcam-like frames with a known snow depth.

They are a check on the training code: if it cannot learn depth from these, it is broken.
They are far easier than real frames, so a good score here says nothing about real ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from badger_snow.images import MODEL_SIZE

DAYS = 100
FRAMES_PER_DAY = 3
MAX_DEPTH_IN = 120.0


def draw_frame(depth_in: float, rng: np.random.Generator) -> Image.Image:
    """Snow buries two lift towers, under changing light, haze and drops on the lens."""
    width, height = MODEL_SIZE
    sky, snow = rng.uniform(110, 200), rng.uniform(170, 245)
    image = Image.new("L", MODEL_SIZE, int(sky))
    draw = ImageDraw.Draw(image)
    horizon = height * 0.3
    for x in range(0, width, 24):
        draw.rectangle((x, horizon - rng.uniform(20, 70), x + 14, horizon), fill=60)
    draw.rectangle((0, horizon, width, height), fill=int(snow))
    for x, base, tower in ((120, 0.62, 95), (430, 0.52, 70)):
        ground = base * height
        buried = tower * depth_in / (MAX_DEPTH_IN * 1.2)
        draw.rectangle((x, ground - tower, x + 90, ground - tower + 12), fill=40)
        for post in (x, x + 78):
            draw.rectangle((post, ground - tower, post + 12, ground - buried), fill=40)
    for _ in range(rng.integers(0, 4)):
        x, y, r = rng.uniform(0, width), rng.uniform(0, height), rng.uniform(10, 40)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=int(rng.uniform(90, 200)))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2)))
    haze = rng.uniform(0, 0.6)
    pixels = np.asarray(image) * (1 - haze) + 180 * haze + rng.normal(0, 4, (height, width))
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).convert("RGB")


def dataset(
    days: int = DAYS, frames_per_day: int = FRAMES_PER_DAY, seed: int = 0
) -> tuple[pd.DataFrame, list[Image.Image], np.ndarray]:
    """The same three things as images.load_dataset, plus the true depth in frames.depth_in."""
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.date_range("2026-01-01", periods=days), frames_per_day)
    depth = rng.uniform(0, MAX_DEPTH_IN, days)
    # As with the real labels, the median is off by an error that grows with depth, and the
    # interval reflects that.
    spread = 2 + 0.08 * depth
    median = (depth + rng.normal(0, spread)).clip(min=0)
    half_width = 1.28 * spread
    labels = np.column_stack([(median - half_width).clip(min=0), median, median + half_width])
    frames = pd.DataFrame({"date": dates, "depth_in": np.repeat(depth, frames_per_day)})
    pictures = [draw_frame(d, rng) for d in np.repeat(depth, frames_per_day)]
    return frames, pictures, np.repeat(labels, frames_per_day, axis=0)
