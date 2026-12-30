"""Predict an interval for snow depth from a webcam frame.

A pretrained network turns each frame into features and is never trained here. Only a small
linear layer on top is, because one winter holds few independent examples.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, to_tensor

from badger_snow import images, synthetic
from badger_snow.baselines import QUANTILES
from badger_snow.capture import DEFAULT_DIR
from badger_snow.labels import read_table
from badger_snow.metrics import coverage

# The camera is fixed, so where something appears matters. Average features within each cell
# of a coarse grid, rather than over the whole frame, to keep some of that.
GRID = (3, 5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Labels are intervals. Swanson's rule stands in for the full distribution by putting these
# weights on its 10th, 50th and 90th percentiles.
LABEL_WEIGHTS = (0.3, 0.4, 0.3)

# Few on purpose. On synthetic frames, longer training gave a higher held-out loss and
# intervals that were too narrow. Revisit once there are enough real frames.
STEPS = 200
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1.0
BATCH = 16
BLOCKS = 5
MIN_DAYS_TO_SCORE = 20


def build_backbone(pretrained: bool = True) -> nn.Module:
    network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    layers = list(network.children())[:-2]  # without the pooling and classification layers
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(GRID), nn.Flatten()).eval()


@torch.inference_mode()
def extract_features(backbone: nn.Module, pictures: Iterable[Image.Image]) -> np.ndarray:
    """Turn pictures into features, holding only one batch of pictures at a time."""
    outputs = []
    for batch in batched(pictures, BATCH, strict=False):
        tensors = [normalize(to_tensor(picture), IMAGENET_MEAN, IMAGENET_STD) for picture in batch]
        outputs.append(backbone(torch.stack(tensors)).numpy())
    return np.concatenate(outputs)


def label_loss(predicted: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Pinball loss for each frame, averaged over quantiles and over the label's spread.

    Training on the median alone would treat the labels as exact and give intervals that
    are too narrow.
    """
    quantiles = torch.tensor(QUANTILES)
    weights = torch.tensor(LABEL_WEIGHTS)
    error = labels[:, None, :] - predicted[:, :, None]  # frame, quantile, label point
    loss = torch.maximum(quantiles[:, None] * error, (quantiles[:, None] - 1) * error)
    return (loss * weights).sum(dim=2).mean(dim=1)


def label_quantiles(labels: np.ndarray) -> np.ndarray:
    """Quantiles of depth over all frames, including the spread within each label."""
    counts = [round(10 * weight) for weight in LABEL_WEIGHTS]
    return np.quantile(np.repeat(labels, counts, axis=1), QUANTILES)


class QuantileHead(nn.Module):
    """A linear layer whose three outputs cannot cross.

    It starts out predicting the overall spread of the labels whatever the frame shows, so
    stopping training early leaves it closer to that than to an overfitted answer.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.tensor(features.mean(axis=0), dtype=torch.float32))
        self.register_buffer("std", torch.tensor(features.std(axis=0) + 1e-3, dtype=torch.float32))
        self.scale = max(float(labels.std()), 1.0)
        low, self.center, high = label_quantiles(labels)
        self.linear = nn.Linear(features.shape[1], len(QUANTILES))
        nn.init.zeros_(self.linear.weight)
        gaps = torch.tensor([self.center - low, high - self.center]) / self.scale
        with torch.no_grad():
            self.linear.bias[0] = 0.0
            self.linear.bias[1:] = torch.log(torch.expm1(gaps.clamp(min=1e-3)))  # undo softplus

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Dividing by the root of the width keeps the output's scale independent of it.
        scaled = (features - self.mean) / self.std / features.shape[1] ** 0.5
        middle, below, above = self.linear(scaled).unbind(dim=1)
        softplus = nn.functional.softplus
        columns = [middle - softplus(below), middle, middle + softplus(above)]
        return self.center + self.scale * torch.stack(columns, dim=1)


def fit(features: np.ndarray, labels: np.ndarray) -> QuantileHead:
    head = QuantileHead(features, labels)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        [
            {"params": [head.linear.weight], "weight_decay": WEIGHT_DECAY},
            {"params": [head.linear.bias], "weight_decay": 0.0},
        ],
        lr=LEARNING_RATE,
    )
    for _ in range(STEPS):
        optimizer.zero_grad()
        label_loss(head(x), y).mean().backward()
        optimizer.step()
    return head


@torch.inference_mode()
def predict(head: QuantileHead, features: np.ndarray) -> np.ndarray:
    return head(torch.tensor(features, dtype=torch.float32)).numpy().clip(min=0)


def time_blocks(dates: pd.Series, blocks: int = BLOCKS) -> np.ndarray:
    """Assign frames to consecutive blocks of days, so that no day is split."""
    days = np.sort(dates.unique())
    block_of_day = np.arange(len(days)) * blocks // len(days)
    return block_of_day[np.searchsorted(days, dates.to_numpy())]


def cross_validate(
    features: np.ndarray, labels: np.ndarray, dates: pd.Series, truth: np.ndarray | None = None
) -> pd.DataFrame:
    """Score the model and a constant prediction on blocks of days held out from fitting.

    Coverage is only reported against a known true depth. Checking intervals against labels
    would count the labels' own error twice and make good intervals look too narrow.
    """
    blocks = time_blocks(dates)
    model = np.empty_like(labels)
    constant = np.empty_like(labels)
    for block in np.unique(blocks):
        held_out = blocks == block
        model[held_out] = predict(fit(features[~held_out], labels[~held_out]), features[held_out])
        constant[held_out] = label_quantiles(labels[~held_out])
    rows = {}
    for name, predicted in {"constant": constant, "image model": model}.items():
        loss = label_loss(torch.tensor(predicted), torch.tensor(labels))
        rows[name] = {
            "loss_against_labels_in": float(loss.mean()),
            "mean_width_in": float((predicted[:, 2] - predicted[:, 0]).mean()),
        }
        if truth is not None:
            rows[name]["coverage_80"] = coverage(truth, predicted[:, 0], predicted[:, 2])
    return pd.DataFrame(rows).T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=Path, default=DEFAULT_DIR, help="default: %(default)s")
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use drawn frames with a known depth, to check that the model can learn",
    )
    args = parser.parse_args(argv)
    torch.manual_seed(0)

    if args.synthetic:
        frames, pictures, labels = synthetic.dataset()
    else:
        daily = read_table(args.labels / "daily.csv")
        frames, pictures, labels = images.load_dataset(args.frames, daily)
    if frames.empty:
        print("No daylight frames with a depth label.", file=sys.stderr)
        return 1
    days = frames["date"].nunique()
    print(f"{len(frames)} frames from {days} days")

    features = extract_features(build_backbone(), pictures)
    if days >= MIN_DAYS_TO_SCORE:
        truth = frames["depth_in"].to_numpy() if args.synthetic else None
        print(cross_validate(features, labels, frames["date"], truth).round(2).to_string())
        return 0

    predicted = predict(fit(features, labels), features)
    print(f"Too few days to score: this needs {MIN_DAYS_TO_SCORE}. Fitted to every frame instead,")
    print("which shows that the code runs, not that the model works.")
    print(f"label     {labels[-1].round(1)}\npredicted {predicted[-1].round(1)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
