import numpy as np
import pandas as pd
import pytest
import torch

from badger_snow import image_model as m
from badger_snow import synthetic
from badger_snow.metrics import pinball_loss


def test_loss_is_the_pinball_loss_averaged_over_the_label():
    predicted, label = [10.0, 20.0, 40.0], [15.0, 25.0, 35.0]
    expected = np.mean(
        [
            sum(w * pinball_loss([y], [p], q) for w, y in zip(m.LABEL_WEIGHTS, label, strict=True))
            for q, p in zip(m.QUANTILES, predicted, strict=True)
        ]
    )
    loss = m.label_loss(torch.tensor([predicted]), torch.tensor([label]))
    assert loss.item() == pytest.approx(expected)


def test_without_information_the_model_learns_the_labels_interval():
    features = np.zeros((30, 4))
    labels = np.tile([20.0, 30.0, 45.0], (30, 1))
    predicted = m.predict(m.fit(features, labels), features)
    np.testing.assert_allclose(predicted[0], [20, 30, 45], atol=1.5)


def test_a_model_without_information_does_not_beat_the_constant():
    dates = pd.Series(pd.date_range("2026-01-01", periods=30))
    rng = np.random.default_rng(0)
    labels = rng.uniform(20, 80, 30)[:, None] + [-10.0, 0.0, 15.0]
    loss = m.cross_validate(np.zeros((30, 4)), labels, dates)["loss_against_labels_in"]
    assert loss["image model"] == pytest.approx(loss["constant"], rel=0.05)


def test_predictions_do_not_cross_far_from_the_training_data():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 8))
    middle = 50 + 20 * features[:, 0]
    head = m.fit(features, np.column_stack([middle - 5, middle, middle + 5]))
    predicted = m.predict(head, 20 * rng.normal(size=(200, 8)))
    assert (np.diff(predicted, axis=1) >= 0).all()
    assert (predicted >= 0).all()


def test_blocks_are_consecutive_and_never_split_a_day():
    dates = pd.Series(np.repeat(pd.date_range("2026-01-01", periods=10), 3)).sample(
        frac=1, random_state=0
    )
    blocks = pd.Series(m.time_blocks(dates, blocks=5), index=dates.to_numpy()).sort_index()
    assert blocks.groupby(level=0).nunique().eq(1).all()
    assert blocks.is_monotonic_increasing
    assert blocks.value_counts().eq(6).all()


def test_frame_position_is_kept_in_the_features():
    left, right = np.zeros((2, *m.images.MODEL_SIZE[::-1], 3), dtype=np.uint8)
    left[:, :200] = 255
    right[:, -200:] = 255
    backbone = m.build_backbone(pretrained=False)
    features = m.extract_features(backbone, [m.Image.fromarray(x) for x in (left, right)])
    assert features.shape == (2, 512 * m.GRID[0] * m.GRID[1])
    assert not np.allclose(features[0], features[1], rtol=0.05)


def test_depth_can_be_learned_from_pixels():
    # Random weights spare the tests a download. They learn less than pretrained ones, but a
    # model that ignored the pixels could not beat the constant prediction at all.
    torch.manual_seed(0)
    frames, pictures, labels = synthetic.dataset(days=60, frames_per_day=1)
    features = m.extract_features(m.build_backbone(pretrained=False), pictures)
    scores = m.cross_validate(features, labels, frames["date"], frames["depth_in"].to_numpy())
    loss = scores["loss_against_labels_in"]
    assert loss["image model"] < 0.8 * loss["constant"]
