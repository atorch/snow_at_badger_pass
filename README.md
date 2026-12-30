# snow_at_badger_pass

Can a model look at the [Badger Pass webcam](https://www.nps.gov/media/webcam/view.htm?id=81B46503-1DD8-B71B-0BABF33689031F0B&r=/yose/learn/photosmultimedia/webcams.htm)
in Yosemite and give a prediction interval for the depth of the snowpack?

**Status:** there is no image model yet, because no public archive of past frames has turned
up. This repo captures frames from now on, builds the depth labels, and scores baselines that
do not use images. An image model has to be compared with those.

## Images

The webcam page shows `https://pixelcaster.com/aramark/yosemite-ski.jpg`, which is replaced
every few minutes. Older frames are not served, so a frame that is not saved is lost.

`deploy/install_capture.sh` installs a systemd user timer that saves a frame every 15 minutes
from 06:00 to 19:45 park time.

* Frames go to `~/.local/share/badger-snow/frames`, outside the repo, so `git clean` cannot
  delete them. They are not committed: they belong to the webcam operator.
* Capture stops if the disk has less than 10 GB free or the frames exceed 5 GB.
* It only runs while the laptop is awake and you are logged in, so expect gaps.
* To back up to S3: `aws s3 sync ~/.local/share/badger-snow/frames s3://YOUR-BUCKET/frames`
* To stop: `deploy/install_capture.sh --uninstall`. This keeps the frames.

## Snow depth

I found no public snow depth sensor at Badger Pass itself. These are the closest sources:

| Source | What it is | Where | How often |
|---|---|---|---|
| [Peregoy Meadows snow course](https://cdec.water.ca.gov/dynamicapp/staMeta?station_id=PGM) | **Measured** by a surveyor with a snow tube | 3.4 km east, 200 ft lower | About 4 times a winter, since 1931 |
| CDEC sensors, such as [Gin Flat](https://cdec.water.ca.gov/dynamicapp/staMeta?station_id=GIN) and [Ostrander Lake](https://cdec.water.ca.gov/dynamicapp/staMeta?station_id=STR) | **Measured** by an ultrasonic ranger on a mast | 10 to 32 km away | Daily, since 2004 or later |
| [SNODAS](https://nsidc.org/data/g02158) | **Modeled** on a 1 km grid, using ground, air and satellite data | Badger Pass itself | Daily, since 2003 |

`uv run badger-labels` downloads all three into `labels/`.

Things to know before training on them:

* **Sensors fail in misleading ways.** Without an echo they report 200 inches or more, often
  during storms. They also freeze for weeks: Gin Flat read exactly 0 all through the winter
  of 2016, while surveyors at Peregoy Meadows measured more than 50 inches. `cdec.clean_sensor` removes both.
* **SNODAS errors last all winter.** At Peregoy Meadows it averaged 56 inches too deep in 2011
  and 24 inches too shallow in 2006. More days from one winter do not average that out.
* **Nothing here checks depth at Badger Pass itself.** Peregoy Meadows is the nearest check.

## Prediction intervals

The hinge loss for intervals is the pinball, or quantile, loss. Minimizing it at quantile *q*
estimates the *q*-th quantile of depth given the inputs, so fitting the 10th and 90th
percentiles gives an 80% interval.
[quantile_regression_example](https://github.com/atorch/quantile_regression_example) shows the
idea on simulated data where, as with snow depth, the spread of Y grows with X.

`uv run badger-baselines` predicts depth at Peregoy Meadows without images, for 86 surveys in
22 winters. Each winter is predicted by a model fitted to the others. Units are inches.

| Baseline | Mean pinball loss | Median absolute error | Coverage of 80% interval | Mean width |
|---|---|---|---|---|
| Climatology (time of year only) | 8.69 | 27.0 | 72% | 81 |
| Sensors | 3.09 | 6.4 | 78% | 27 |
| SNODAS | 3.67 | 8.5 | 74% | 34 |
| Sensors + SNODAS | **2.29** | 5.2 | 72% | 18 |

The intervals are somewhat too narrow, covering 72% to 78% instead of 80%. The scores that
use sensors are slightly optimistic, because the stuck sensor rule was written after looking
at these errors.

## Next steps

1. Collect frames, including bare ground, storms, fog and a full melt.
2. Label each day with the sensors + SNODAS model and its interval.
3. Start with a small quantile head on a frozen pretrained network. Frames from one winter are
   highly correlated, so the effective sample size is closer to the number of storms than the
   number of frames. Hold out whole blocks of time, never random frames.
4. Compare it with climatology and with the labels' own error against the surveys.

## Development

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
