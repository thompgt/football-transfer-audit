"""Which inputs carry the regional gap? A refit test with paired intervals.

The first version shuffled one feature at a time on a fitted model and
re-measured the largest regional gap. That had three problems:

* it ran on the raw-fee comparison model, not the audited one;
* shuffling a strong feature makes the model worse *for everyone*, so the
  "gap removed" mixed "this feature carried the group signal" with "the
  predictions got noisier";
* five repeats and no interval.

Two measurements replace it, both on the audited (season-deflated) forest:

**Drop-column refit.** Retrain without the feature and re-measure the gap.
The model can re-route through correlated inputs, so this measures what the
gap depends on that nothing else can supply. The difference in gap is given a
paired bootstrap interval: the same resampled holdout rows score both models.

**Between- vs within-region permutation.** Shuffling a feature *within* each
region destroys the link to the individual but keeps each region's
distribution of that feature; shuffling it across the whole holdout destroys
both. Both damage accuracy alike, so the difference between them isolates the
part of the gap that travels through the feature's *differences between
regions*, which is what a proxy is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fta import config
from fta.fairness import conclusive, group_residual_table


def _gap_groups(y, pred, regions) -> list:
    table = conclusive(group_residual_table(y, pred, regions, n_samples=1))
    return list(table["group"])


def max_gap(resid, regions, groups) -> float:
    """Largest |mean(group) - mean(rest)| over ``groups``."""
    resid = np.asarray(resid, float)
    regions = np.asarray(regions)
    gaps = [abs(resid[regions == g].mean() - resid[regions != g].mean()) for g in groups
            if (regions == g).any() and (regions != g).any()]
    return float(max(gaps)) if gaps else float("nan")


def paired_gap_diff_ci(resid_a, resid_b, regions, groups, n_samples=config.BOOTSTRAP_SAMPLES,
                       confidence=config.CONFIDENCE_LEVEL, seed=config.RANDOM_SEED):
    """Percentile interval for ``max_gap(a) - max_gap(b)``, resampling holdout rows jointly."""
    rng = np.random.default_rng(seed)
    regions = np.asarray(regions)
    n = len(regions)
    diffs = np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, n, n)
        diffs[i] = max_gap(resid_a[idx], regions[idx], groups) - max_gap(resid_b[idx], regions[idx], groups)
    diffs = diffs[~np.isnan(diffs)]
    alpha = 1 - confidence
    return tuple(float(v) for v in np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def proxy_leakage(make_model, X_train, y_train_def, X_test, y_test, regions_test, scale_test,
                  n_repeats: int = 10, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Per feature: gap after a drop-column refit (with paired CI) and the between-region share."""
    rng = np.random.default_rng(seed)
    y_test = np.asarray(y_test, float)
    scale_test = np.asarray(scale_test, float)
    regions_test = np.asarray(regions_test)

    base = make_model().fit(X_train, y_train_def)
    base_resid = base.predict(X_test) * scale_test - y_test
    groups = _gap_groups(y_test, base_resid + y_test, regions_test)
    base_gap = max_gap(base_resid, regions_test, groups)

    rows = []
    for col in X_train.columns:
        keep = [c for c in X_train.columns if c != col]
        refit = make_model().fit(X_train[keep], y_train_def)
        refit_resid = refit.predict(X_test[keep]) * scale_test - y_test
        refit_gap = max_gap(refit_resid, regions_test, groups)
        lo, hi = paired_gap_diff_ci(base_resid, refit_resid, regions_test, groups)

        between, within = [], []
        for _ in range(n_repeats):
            Xb = X_test.copy()
            Xb[col] = rng.permutation(Xb[col].to_numpy())
            between.append(max_gap(base.predict(Xb) * scale_test - y_test, regions_test, groups))
            Xw = X_test.copy()
            for g in np.unique(regions_test):
                m = regions_test == g
                Xw.loc[m, col] = rng.permutation(Xw.loc[m, col].to_numpy())
            within.append(max_gap(base.predict(Xw) * scale_test - y_test, regions_test, groups))
        rows.append({
            "feature": col,
            "baseline_max_gap": base_gap,
            "refit_max_gap": refit_gap,
            "gap_removed": base_gap - refit_gap,
            "gap_removed_ci_low": lo,
            "gap_removed_ci_high": hi,
            "within_region_perm_gap": float(np.mean(within)),
            "between_region_perm_gap": float(np.mean(between)),
            # > 0: shuffling across regions removes more gap than shuffling within
            # them, i.e. the feature's between-region differences carry the gap.
            "between_region_effect": float(np.mean(within) - np.mean(between)),
        })
    return pd.DataFrame(rows).sort_values("gap_removed", ascending=False).reset_index(drop=True)
