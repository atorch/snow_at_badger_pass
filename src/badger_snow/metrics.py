"""Losses for prediction intervals.

The "hinge loss" for intervals is the pinball (quantile) loss: a tilted hinge that is
minimized, in expectation, by the true quantile. Fitting one quantile near each end of
the distribution gives a prediction interval.

For a small worked example with linear and gradient boosted quantile regression, see
https://github.com/atorch/quantile_regression_example
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def pinball_loss(actual: ArrayLike, predicted: ArrayLike, quantile: float) -> float:
    error = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.mean((np.asarray(lower) <= actual) & (actual <= np.asarray(upper))))
