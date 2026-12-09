"""Known-answer tests for the relative-error conformal interval."""

from __future__ import annotations

import numpy as np
import pytest

from fta.conformal import (
    absolute_interval,
    conformal_quantile,
    coverage_by_band,
    relative_interval,
    relative_scores,
)


def test_relative_interval_scales_with_the_prediction():
    lo, hi = relative_interval(np.array([10.0, 100.0]), 0.5)
    assert lo.tolist() == pytest.approx([5.0, 50.0])
    assert hi.tolist() == pytest.approx([15.0, 150.0])


def test_relative_interval_never_goes_below_zero_and_reflates():
    lo, hi = relative_interval(np.array([2.0]), 1.5, scale=np.array([10.0]))
    assert lo[0] == 0.0 and hi[0] == pytest.approx(50.0)


def test_conformal_quantile_covers_the_promised_share_on_exchangeable_data():
    rng = np.random.default_rng(0)
    pred = rng.uniform(5, 100, 4000)
    y = pred * rng.lognormal(0, 0.4, 4000)  # multiplicative noise
    r = conformal_quantile(relative_scores(y[:2000], pred[:2000]), 0.9)
    lo, hi = relative_interval(pred[2000:], r)
    covered = (y[2000:] >= lo) & (y[2000:] <= hi)
    assert covered.mean() == pytest.approx(0.9, abs=0.03)
    # ...and keeps it at both ends of the price range, which a constant width cannot.
    bands = (pred[2000:] > np.median(pred[2000:])).astype(int)
    by = {b["band"]: b["coverage"] for b in coverage_by_band(y[2000:], lo, hi, bands)}
    assert abs(by[0] - by[1]) < 0.05
    ra = conformal_quantile(np.abs(y[:2000] - pred[:2000]), 0.9)
    alo, ahi = absolute_interval(pred[2000:], ra)
    acov = (y[2000:] >= alo) & (y[2000:] <= ahi)
    assert acov[bands == 0].mean() - acov[bands == 1].mean() > 0.1
