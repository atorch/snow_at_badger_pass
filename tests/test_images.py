import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from badger_snow import images

DAILY = pd.DataFrame(
    {"low_in": [20.0, 27.0], "median_in": [29.0, 36.0], "high_in": [36.0, 43.0]},
    index=pd.DatetimeIndex(["2026-12-29", "2026-12-30"], name="date"),
)


def save_frame(root, name, brightness=150, banner="December 30 2026"):
    image = Image.new("RGB", (1920, 1086), (brightness,) * 3)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 650, 33), fill=(220, 50, 60))
    draw.text((8, 8), banner, fill="white")
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=60)
    return path


def test_the_printed_date_never_reaches_the_model(tmp_path):
    one = save_frame(tmp_path, "one.jpg", banner="December 30 2026 - 08:52 AM")
    two = save_frame(tmp_path, "two.jpg", banner="July 4 2027 - 11:11 PM")
    assert one.read_bytes() != two.read_bytes()
    first, second = (np.asarray(images.load_image(path)) for path in (one, two))
    assert first.shape == (images.MODEL_SIZE[1], images.MODEL_SIZE[0], 3)
    np.testing.assert_array_equal(first, second)
    assert np.ptp(first) <= 2  # nothing left of the banner, not even smearing


def test_frame_date_is_the_day_in_the_park(tmp_path):
    save_frame(tmp_path, "2026/12/31/20261231T010000Z.jpg")  # 5 PM on the 30th
    save_frame(tmp_path, "2026/12/31/20261231T170000Z-1a2b3c4d.jpg")  # 9 AM on the 31st
    frames = images.find_frames(tmp_path)
    assert frames["date"].tolist() == [pd.Timestamp("2026-12-30"), pd.Timestamp("2026-12-31")]


def test_dataset_pairs_each_daylight_frame_with_its_label(tmp_path):
    save_frame(tmp_path, "20261229T180000Z.jpg")
    save_frame(tmp_path, "20261230T130000Z.jpg", brightness=5)  # before dawn
    save_frame(tmp_path, "20261230T180000Z.jpg")
    save_frame(tmp_path, "20261231T180000Z.jpg")  # no label yet
    frames, pictures, labels = images.load_dataset(tmp_path, DAILY)
    assert [path.name for path in frames["path"]] == [
        "20261229T180000Z.jpg",
        "20261230T180000Z.jpg",
    ]
    assert len(list(pictures)) == 2
    assert labels.tolist() == [[20, 29, 36], [27, 36, 43]]


@pytest.mark.parametrize("names", [[], ["20261231T180000Z.jpg"]])
def test_no_usable_frames_gives_an_empty_dataset(tmp_path, names):
    for name in names:
        save_frame(tmp_path, name)
    frames, pictures, labels = images.load_dataset(tmp_path, DAILY)
    assert frames.empty and list(pictures) == [] and len(labels) == 0


def test_pictures_are_only_loaded_when_used(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(images, "load_image", loaded.append)
    save_frame(tmp_path, "20261229T180000Z.jpg")
    save_frame(tmp_path, "20261230T180000Z.jpg")
    _, pictures, _ = images.load_dataset(tmp_path, DAILY)
    assert len(loaded) == 0
    next(pictures)
    assert len(loaded) == 1


def test_a_bright_banner_does_not_make_a_night_frame_light(tmp_path):
    night = save_frame(tmp_path, "night.jpg", brightness=int(images.MIN_BRIGHTNESS) - 2)
    day = save_frame(tmp_path, "day.jpg", brightness=int(images.MIN_BRIGHTNESS) + 2)
    assert images.is_dark(night)
    assert not images.is_dark(day)
