"""What each technique changed: a with / without comparison for every one.

``fta.techniques`` shows how each technique works. This module answers the
question an audience actually asks of a technique: *what did it do to the
model?* For every technique it scores two versions of the same thing on the
same scorecard (``fta.fairness.build_scorecard``), one with the technique and
one without, so the difference is the technique's measured contribution:

* **Pipeline choices the audited model ships with** - temporal split,
  pre-window FIFA edition, season-deflated target, cross-validated feature
  set. *Without* is the model rebuilt with that one choice reverted.
* **Fairness interventions that were tried and not adopted** - reweighting,
  league-error weights, a regularised forest, the hierarchical model and the
  residual balancer. *Without* is the model they modify.
* **The verdict rule** - bootstrap intervals and minimum support. *Without* is
  the verdict read off point estimates for every reportable group.
* **Conformal intervals** - *without* is the naive interval built from the
  forest's in-sample residuals.

Diagnostics (Simpson grids, calibration, shadow model, SHAP) change no
prediction, so they carry no ablation; the app reports what they found.

``run_impact`` returns one JSON-ready dict, written by ``scripts/run_audit.py``
into ``results/techniques.json`` under ``"impact"``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fta import config
from fta.explorer import PRIMARY_FEATURE_SET, make_forest
from fta.fairness import group_residual_table
from fta.pipeline import build_dataset, join_scope
from fta.techniques import evaluate, stratified_indices

# Interventions already scored in ``fta.techniques.run_all``: (without, with).
INTERVENTION_PAIRS = {
    "inverse-frequency-weights": ("rf_season_deflated", "rf_weighted"),
    "league-error-weights": ("rf_season_deflated", "rf_league_error_weighted"),
    "conservative-forest": ("rf_season_deflated", "rf_conservative"),
    "hierarchical-model": ("rf_season_deflated", "hierarchical"),
    "residual-balancer": ("rf_season_deflated", "residual_balancer"),
    "recalibration": ("rf_season_deflated", "recalibrated"),
}


def _fit_predict(X_tr, y_tr_def, X_te, scale_te):
    model = make_forest()
    model.fit(X_tr, y_tr_def)
    return model.predict(X_te) * np.asarray(scale_te)


def _deflated(featured, idx, agg):
    seasons = featured.loc[idx, "Season_transferred"]
    y = featured.loc[idx, "Transfer_fee_in_mln"].astype(float)
    return agg.deflate(y, seasons), agg.reflate(np.ones(len(idx)), seasons).to_numpy(), y.to_numpy()


def point_estimate_verdict(y_true, y_pred, regions) -> dict:
    """The verdict without bootstrap intervals or minimum support.

    What the notebook did: every reportable group (n >= MIN_REPORTABLE) counts,
    its gap is its mean residual minus the global mean, and a point-estimate
    gap above the threshold is a FAIL. Shown next to the audit's rule so the
    effect of the rule on the verdict is visible.
    """
    table = group_residual_table(y_true, y_pred, regions, n_samples=1)
    counted = table[table["n"] >= config.MIN_REPORTABLE].copy()
    counted["residual_gap"] = counted["mean_residual"] - table.attrs["global_mean_residual"]
    gaps = counted["residual_gap"].abs()
    worst = counted.loc[gaps.idxmax()] if len(counted) else None
    max_gap = float(gaps.max()) if len(counted) else float("nan")
    return {
        "status": "FAIL" if max_gap > config.BIAS_GAP_THRESHOLD else "PASS",
        "max_gap": max_gap,
        "worst_group": None if worst is None else str(worst["group"]),
        "worst_n": None if worst is None else int(worst["n"]),
        "groups_counted": int(len(counted)),
        "groups": [{"group": str(r.group), "n": int(r.n), "gap": float(r.residual_gap)}
                   for r in counted.itertuples()],
    }


def verdict_rule_impact(primary: dict, y_true, y_pred, regions) -> dict:
    solid = [r for r in primary["regions"] if str(r["verdict"]).startswith("conclusive")]
    return {
        "without": point_estimate_verdict(y_true, y_pred, regions),
        "with": {"status": primary["status"], "max_gap": primary["max_gap"],
                 "groups_counted": len(solid),
                 "breaching": [{"group": r["group"], "n": r["n"], "gap": r["residual_gap"],
                                "ci_low": r["gap_ci_low"], "ci_high": r["gap_ci_high"],
                                "ci_level": r["gap_ci_level"]}
                               for r in solid if abs(r["residual_gap"]) > config.BIAS_GAP_THRESHOLD]},
        "threshold": config.BIAS_GAP_THRESHOLD,
        "global_mean_residual": primary["global_mean_residual"],
    }


def conformal_variants(in_sample_pred, oob_pred, y_train_def, deflated_pred, scale, y_true, regions,
                       level=0.9) -> dict:
    """Coverage of a 90% interval built three ways, overall, per region and per fee quintile.

    ``in_sample``: constant width from the forest's in-sample residuals (too small).
    ``without``: constant width from out-of-bag residuals (the first shipped version).
    ``with``: relative width from out-of-bag residuals (``fta.conformal``, shipped now).
    """
    from fta.conformal import (
        absolute_interval,
        conformal_quantile,
        coverage_by_band,
        relative_interval,
        relative_scores,
    )

    y_true = np.asarray(y_true, float)
    regions = np.asarray(regions)
    band = pd.qcut(deflated_pred, 5, labels=False, duplicates="drop")
    y_tr = np.asarray(y_train_def, float)
    variants = {
        "in_sample": absolute_interval(deflated_pred, conformal_quantile(np.abs(in_sample_pred - y_tr), level), scale),
        "without": absolute_interval(deflated_pred, conformal_quantile(np.abs(oob_pred - y_tr), level), scale),
        "with": relative_interval(deflated_pred, conformal_quantile(relative_scores(y_tr, oob_pred), level), scale),
    }
    out = {"level": level}
    for name, (lo, hi) in variants.items():
        cov = (y_true >= lo) & (y_true <= hi)
        by = [{"region": g, "n": int((regions == g).sum()), "coverage": float(cov[regions == g].mean())}
              for g in pd.unique(regions) if (regions == g).sum() >= config.MIN_REPORTABLE]
        out[name] = {"coverage": float(cov.mean()), "mean_width": float((hi - lo).mean()),
                     "zero_lower_bounds": int((lo <= 0).sum()),
                     "by_region": sorted(by, key=lambda r: -r["n"]),
                     "by_band": coverage_by_band(y_true, lo, hi, band)}
    return out


def run_impact(featured, X, split, agg, X_ten, techniques: dict) -> dict:
    """Every with / without comparison, on the audit's 2018 holdout."""
    tr, te = split.train_idx, split.test_idx
    regions = featured["Region"]
    y_tr_def, _, _ = _deflated(featured, tr, agg)
    _, scale_te, y_te = _deflated(featured, te, agg)
    reg_te = regions.loc[te].to_numpy()
    models = {m["model"]: m for m in techniques["models"]}
    primary = models["rf_season_deflated"]
    primary_model = make_forest(oob_score=True).fit(X.loc[tr], y_tr_def)
    primary_pred = primary_model.predict(X.loc[te]) * scale_te

    out = {"pairs": {}}

    def pair(slug, without, with_, **extra):
        out["pairs"][slug] = {"without": without, "with": with_, **extra}

    # ---- temporal split: the same forest, scored on a stratified random 70/30 split
    y_raw = featured["Transfer_fee_in_mln"].astype(float)
    r_tr, r_te = stratified_indices(regions, y_raw)
    r_tr, r_te = featured.index[r_tr], featured.index[r_te]
    ry_tr, _, _ = _deflated(featured, r_tr, agg)
    _, r_scale, ry_te = _deflated(featured, r_te, agg)
    random_pred = _fit_predict(X.loc[r_tr], ry_tr, X.loc[r_te], r_scale)
    pair("temporal-split",
         evaluate("stratified_random", "Without", "Stratified random 70/30 split (the notebook's)",
                  ry_te, random_pred, regions.loc[r_te].to_numpy()),
         primary, n_without=int(len(r_te)), n_with=int(len(te)),
         holdout_rows_in_train=int((featured.loc[r_tr, "Season_transferred"] == config.HOLDOUT_SEASON).sum()))

    # ---- pre-window FIFA edition: rebuild the dataset on the post-move join
    leaky_df, leaky_X, leaky_split, leaky_agg = build_dataset(
        PRIMARY_FEATURE_SET, joined=join_scope(edition_offset=config.FIFA_EDITION_OFFSET - 1))
    l_tr, l_te = leaky_split.train_idx, leaky_split.test_idx
    ly_tr, _, _ = _deflated(leaky_df, l_tr, leaky_agg)
    _, l_scale, ly_te = _deflated(leaky_df, l_te, leaky_agg)
    pair("leak-free-fifa",
         evaluate("post_move_fifa", "Without", "FIFA edition released after the move",
                  ly_te, _fit_predict(leaky_X.loc[l_tr], ly_tr, leaky_X.loc[l_te], l_scale),
                  leaky_df.loc[l_te, "Region"].to_numpy()),
         primary, n_without=int(len(l_te)), n_with=int(len(te)),
         n_matched_without=int(len(leaky_df)), n_matched_with=int(len(featured)))

    # ---- season deflation: the same forest on raw fees
    raw = make_forest().fit(X.loc[tr], y_raw.loc[tr]).predict(X.loc[te])
    pair("season-deflation", evaluate("rf_raw_fee", "Without", "Raw fee target", y_te, raw, reg_te), primary,
         season_median=[{"season": int(s), "median": float(v)} for s, v in agg.season_median_.items()],
         holdout_scale=float(np.median(scale_te)))

    # ---- feature set: the original ten factors
    pair("feature-selection",
         evaluate("rf_ten_factors", "Without", "The original ten factors",
                  y_te, _fit_predict(X_ten.loc[tr], y_tr_def, X_ten.loc[te], scale_te), reg_te),
         primary, features_without=list(X_ten.columns), features_with=list(X.columns))

    # ---- fairness interventions, already scored by fta.techniques
    for slug, (without, with_) in INTERVENTION_PAIRS.items():
        pair(slug, models[without], models[with_])

    # ---- the verdict rule and the conformal interval
    out["verdict_rule"] = verdict_rule_impact(primary, y_te, primary_pred, reg_te)
    out["conformal"] = conformal_variants(
        primary_model.predict(X.loc[tr]), primary_model.oob_prediction_, y_tr_def.to_numpy(),
        primary_model.predict(X.loc[te]), scale_te, y_te, reg_te)
    return out
