# snow_at_badger_pass

Can a model look at the [Badger Pass webcam](https://www.nps.gov/media/webcam/view.htm?id=81B46503-1DD8-B71B-0BABF33689031F0B&r=/yose/learn/photosmultimedia/webcams.htm)
in Yosemite and give a prediction interval for the depth of the snowpack?

**Status:** the image pipeline runs, but there are not enough frames yet to train or judge a
real model, because no public archive of past frames has turned up. This repo captures frames
from now on, builds the depth labels, and scores baselines that do not use images. An image
model has to be compared with those.

## Images

The webcam page shows `https://pixelcaster.com/aramark/yosemite-ski.jpg`, which is replaced
every few minutes. Older frames are not served, so a frame that is not saved is lost.

`deploy/install_capture.sh` installs a systemd user timer that saves a frame every 15 minutes
from 05:00 to 20:45 park time.

* Frames go to `~/.local/share/badger-snow/frames`, outside the repo, so `git clean` cannot
  delete them. They are not committed: they belong to the webcam operator.
* Capture stops if the disk has less than 10 GB free or the frames exceed 5 GB.
* It only runs while the laptop is awake and you are logged in, so expect gaps.
* Nothing alerts you if it stops working. Check with `journalctl --user -u badger-capture`.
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

* **Sensors fail in misleading ways.** Without an echo they report a huge depth, often during
  storms. They also freeze: Gin Flat read exactly 0 all through the winter of 2016, while
  surveyors at Peregoy Meadows measured more than 50 inches. `cdec.clean_sensors` compares the
  stations with each other to remove most of this, but it cannot catch everything. White Wolf's
  36 inches on 2015-03-30 is probably wrong, and no other station was reporting that day.
* **SNODAS errors last all winter.** At Peregoy Meadows it averaged 57 inches too deep in 2011
  and 32 inches too shallow in 2006. More days from one winter do not average that out.
* **SNODAS is valid at 06:00 UTC**, which is 22:00 PST the evening before its date. During a
  storm it can be a day behind the sensors, which matters when labeling daytime frames.
* **Nothing here checks depth at Badger Pass itself.** Peregoy Meadows is the nearest check.

## Prediction intervals

The hinge loss for intervals is the pinball, or quantile, loss. Minimizing it at quantile *q*
estimates the *q*-th quantile of depth given the inputs, so fitting the 10th and 90th
percentiles gives an 80% interval.
[quantile_regression_example](https://github.com/atorch/quantile_regression_example) shows the
idea on simulated data where, as with snow depth, the spread of Y grows with X.

`uv run badger-baselines` predicts depth at Peregoy Meadows without images, for 85 surveys in
22 winters. Each winter is predicted by a model fitted to the others. Four more surveys are
left out because no sensor had a usable reading that day. Units are inches.

| Baseline | Mean pinball loss | Median absolute error | Coverage of 80% interval (95% range) | Mean width |
|---|---|---|---|---|
| Climatology (time of year only) | 8.68 | 27.0 | 73% (58 to 86%) | 81 |
| Sensors | 2.45 | 5.6 | 79% (68 to 88%) | 22 |
| SNODAS | 3.94 | 9.3 | 75% (60 to 89%) | 36 |
| Sensors + SNODAS | **2.01** | 5.2 | 73% (59 to 86%) | 16 |

* Coverage is below 80% throughout, but 22 winters are too few to say the intervals are
  really too narrow. The ranges come from resampling whole winters.
* The scores that use sensors are optimistic. The checks between stations were written after
  looking at baseline errors, though their thresholds were set from the sensor records alone.
  Without those checks the loss is 3.54 for sensors and 2.85 for sensors + SNODAS.

### Daily estimates for Badger Pass

`uv run badger-daily` writes `labels/daily.csv`, one estimate with an 80% interval per day, to
label the frames with. It applies the sensors + SNODAS baseline to the SNODAS value at Badger
Pass. For 30 December 2026 it gives 36 inches, with an interval of 27 to 43.

Treat these as estimates, not measurements. They assume that what holds at Peregoy Meadows
holds 3.4 km away, and in early winter, when there are no surveys. An image model trained on
them learns to imitate this baseline, so only surveys can show whether it does any better.

## Image model

```
uv sync --all-extras                      # adds PyTorch, CPU only
uv run badger-image-model                 # captured frames
uv run badger-image-model --synthetic     # drawn frames with a known depth
```

A ResNet-18 pretrained on ImageNet turns each frame into features and stays frozen. Only a
linear layer on top is trained, with pinball loss, to predict the 10th, 50th and 90th
percentiles. The loss averages over each label's own interval, so labels are not treated as
exact.

* **The banner is cropped off.** It prints the date on every frame, and a model could read that
  instead of looking at the snow.
* **Scores use blocks of consecutive days held out from fitting**, never random frames.
* **With fewer than 20 days of frames there is no score.** The model is fitted to every frame,
  which shows that the code runs and nothing more.

Synthetic frames check that the training code can learn. On 300 of them, the held-out loss is
3.24 inches, against 9.60 for a constant prediction, and 95% of the 80% intervals contain the
true depth. With other random seeds that was 84 to 92%, so the intervals are a little wide.
These frames are far easier than real ones, so this says nothing about real accuracy.

## Next steps

1. Collect frames, including bare ground, storms, fog and a full melt.
2. Once there are 20 or more days, compare the image model with a constant prediction, and
   check the brightness limit for night frames. Frames from one winter are highly correlated,
   so the effective sample size is closer to the number of storms than the number of frames.
3. Compare it with climatology, and with the labels' own error against the surveys.

## Development

```
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
