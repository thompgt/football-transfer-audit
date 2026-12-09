"""Split-conformal intervals whose width scales with the predicted fee.

The first version used the absolute out-of-bag residual as its conformity
score, so every transfer got the same half-width in deflated units. Fee errors
are multiplicative: a 5 M EUR miss is large on a 6 M EUR deal and small on a
100 M EUR one. A constant width therefore over-covered cheap transfers and
under-covered expensive ones. On the 2018 holdout the promised 80% interval
covered 100% of the cheapest predicted-fee quintile and 53% of the dearest,
and at 90% the lower bound was clipped to 0 M EUR for 138 of 191 transfers.

The score here is the *relative* error ``|y - f(x)| / f(x)`` (normalised
conformal prediction with ``sigma(x) = f(x)``), so the interval is
``f(x) * [1 - r, 1 + r]``. It keeps the finite-sample guarantee for
exchangeable data, narrows the cheap end and widens the dear end. Banding the
calibration set by predicted fee (Mondrian conformal) was tried and covered
worse on 2018, so the radius is global.

Exchangeability is the assumption that matters: calibration residuals come
from 2015-17 and the test season is 2018, and the market level moves between
seasons. Coverage on the holdout is measured and reported, never assumed.
"""

from __future__ import annotations

import numpy as np

_FLOOR = 1e-6


def relative_scores(y, pred) -> np.ndarray:
    """Conformity scores ``|y - pred| / pred`` (pred floored to stay positive)."""
    pred = np.maximum(np.asarray(pred, dtype=float), _FLOOR)
    return np.abs(np.asarray(y, dtype=float) - pred) / pred


def conformal_quantile(scores, level: float) -> float:
    """The ``ceil((n + 1) * level) / n`` empirical quantile of the scores."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))


def relative_interval(pred, radius: float, scale=1.0):
    """``(low, high)`` for predictions ``pred`` (deflated) and a relative radius, reflated by ``scale``."""
    pred = np.asarray(pred, dtype=float)
    scale = np.asarray(scale, dtype=float)
    return np.clip(pred * (1.0 - radius), 0, None) * scale, pred * (1.0 + radius) * scale


def absolute_interval(pred, radius: float, scale=1.0):
    """The old constant-width interval, kept as the comparison case."""
    pred = np.asarray(pred, dtype=float)
    scale = np.asarray(scale, dtype=float)
    return np.clip(pred - radius, 0, None) * scale, (pred + radius) * scale


def coverage_by_band(y, low, high, band_of) -> list[dict]:
    """Coverage within bands of the predicted fee (``band_of``: integer band per row)."""
    y = np.asarray(y, dtype=float)
    covered = (y >= low) & (y <= high)
    band_of = np.asarray(band_of)
    return [{"band": int(b), "n": int((band_of == b).sum()), "coverage": float(covered[band_of == b].mean()),
             "mean_width": float((np.asarray(high) - np.asarray(low))[band_of == b].mean())}
            for b in np.unique(band_of)]
