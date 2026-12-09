"""The notebook's fairness techniques, rebuilt on the audit's own pipeline.

``notebooks/cleaned_model_pipeline.ipynb`` tries a full toolbox of fairness
interventions and diagnostics, but on a random 70/30 split of a one-hot matrix
with leaky aggregates. This module re-implements each technique on the same
footing as ``scripts/run_audit.py``: the strict identity join, the strictly
temporal 2015-17 / 2018 split, fold-safe aggregates, the ten-factor matrix and
the season-deflated target. Every group statistic still goes through
``fta.fairness`` so it carries a bootstrap interval and a support verdict.

Techniques, by where they act in the pipeline:

* **Pre-processing** - inverse-frequency sample weights over Region x fee band;
  error-proportional league weights; a Region x fee-band stratified split
  (shown as a diagnostic: it cannot be the evaluation split for a time series).
* **In-processing** - standard, weighted, league-weighted and regularised
  ("conservative") forests; a hierarchical global + per-region residual model.
* **Post-processing** - a per-region residual balancer.
* **Diagnostics** - Simpson's-paradox sign-consistency grids; calibration by
  predicted-fee bin.
* **Uncertainty** - split-conformal intervals with per-region coverage.
* **Counterfactual** - a region-aware "shadow model" region swap.
* **Explainability** - SHAP (overall and by region) and PDP / ICE curves.

``run_all`` returns one JSON-ready dict; ``scripts/run_audit.py`` writes it to
``results/techniques.json`` and the app's Techniques page only reads it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from fta import config
from fta.fairness import CONCLUSIVE, bootstrap_ci, build_scorecard, group_residual_table

N_FEE_BANDS = 5
HIERARCHY_MIN_GROUP = 80  # training rows a region needs for its own residual model
WEIGHT_CAP = 5.0  # no training row may weigh more than 5x the average
LEAGUE_SHRINKAGE = 10  # pseudo-rows pulling a league's error toward the overall error
BALANCER_SHRINKAGE = config.MIN_SUPPORT  # pseudo-rows pulling a region's shift toward zero
SIMPSON_MIN_GLOBAL = 12
SIMPSON_MIN_WITHIN = 6
PDP_FEATURES = ("Ability_Overall", "Ability_Potential", "Age_Feature", "Contract_Duration")
ALE_BINS = 10
SHADOW_SEEDS = (169, 170, 171, 172, 173)
# The football profile only: no wage, reputation or market context, which carry region signal.
SHADOW_CORE = ("Contract_Duration", "Age_Feature", "Ability_Overall", "Ability_Potential", "Position_Feature",
               "On_Loan")
FEATURE_GROUPS = {
    "Ability (FIFA)": ("Ability_Overall", "Ability_Potential"),
    "Status (wage, reputation)": ("Log_Wage", "Intl_Reputation"),
    "Market context": ("Financial_Strength", "Selling_League_Strength", "Buying_Club_Strength",
                       "Selling_Club_Strength"),
    "Player profile": ("Age_Feature", "Contract_Duration", "Position_Feature", "On_Loan"),
    "Nationality-derived": ("Home_Nation_Transfer", "Passport_Premium"),
    "Hand-built proxies": ("xG_Proxy", "xA_Proxy"),
}
REFERENCE_REGION = "W. Europe"
POSITION_LABELS = {0: "Goalkeeper", 1: "Defender", 2: "Midfielder", 3: "Forward"}
AGE_BINS = [0, 21, 24, 27, 31, 60]
AGE_LABELS = ["≤21", "22-24", "25-27", "28-31", "32+"]


def _forest(min_samples_leaf: int = 2, n_estimators: int = 300, oob: bool = False) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators, max_features="sqrt", min_samples_leaf=min_samples_leaf,
        random_state=config.RANDOM_SEED, n_jobs=-1, oob_score=oob,
    )


# --------------------------------------------------------------- pre-processing
def fee_bands(y, n_bands: int = N_FEE_BANDS) -> pd.Series:
    """Quantile fee bands (0 = cheapest), as in the notebook's ``pd.qcut``."""
    y = pd.Series(y)
    return pd.Series(pd.qcut(y, q=n_bands, labels=False, duplicates="drop"), index=y.index).astype(int)


def inverse_frequency_weights(regions, y, n_bands: int = N_FEE_BANDS, min_group: int = config.MIN_SUPPORT,
                              cap: float = WEIGHT_CAP) -> pd.Series:
    """``w = 1 / (P(region) * P(fee band))``, small regions pooled, capped, mean 1.

    The notebook's pre-processing weights (cell 30) give each region roughly
    equal total mass. Applied to every region, that handed a one-row
    ``Unmapped`` group the mass of 300 West European transfers: the largest
    weight was 47x the smallest and the effective sample fell from 585 to
    about 133. Two guards now apply. Regions below ``min_group`` training rows
    are pooled into one "small regions" group for the weight calculation, and
    weights are capped at ``cap`` times the mean before renormalising.
    """
    regions = pd.Series(regions).reset_index(drop=True)
    counts = regions.map(regions.value_counts())
    pooled = regions.where(counts >= min_group, "small regions")
    bands = fee_bands(pd.Series(y).reset_index(drop=True), n_bands)
    region_freq = pooled.map(pooled.value_counts(normalize=True))
    band_freq = bands.map(bands.value_counts(normalize=True))
    w = 1.0 / (region_freq.to_numpy() * band_freq.to_numpy())
    w = w / w.mean()
    for _ in range(10):  # clip, renormalise, repeat until the cap holds
        w = np.minimum(w, cap)
        w = w / w.mean()
        if w.max() <= cap * (1 + 1e-9):
            break
    return pd.Series(w, index=pd.Series(y).index)


def league_error_weights(X, y, leagues, seasons, shrinkage: float = LEAGUE_SHRINKAGE) -> pd.Series:
    """Up-weight selling leagues the model gets most wrong (notebook cell 22), done safely.

    Three fixes against the notebook version. Errors come from rolling-origin
    fits (each season predicted by a forest trained on earlier training
    seasons only), not a random k-fold that trains on the future. ``leagues``
    should be country-safe keys (``league_key_from``), not raw labels that pool
    China, Switzerland and Greece under "Super League". And each league's MAE
    is shrunk toward the overall MAE by ``n / (n + shrinkage)``, so a league
    seen three times cannot claim the top weight on noise. Rows in the first
    season (no earlier fit) and leagues never scored get weight 1 before
    normalising. Weights run 1 (easiest) to 2 (hardest), mean 1.
    """
    y = np.asarray(y, dtype=float)
    seasons = np.asarray(seasons)
    leagues = np.asarray(leagues)
    err = np.full(len(y), np.nan)
    for season in sorted(pd.unique(seasons))[1:]:
        fit, val = seasons < season, seasons == season
        model = _forest(n_estimators=150).fit(X[fit], y[fit])
        err[val] = np.abs(model.predict(X[val]) - y[val])
    scored = ~np.isnan(err)
    stats = pd.DataFrame({"league": leagues[scored], "err": err[scored]}).groupby("league")["err"].agg(["mean", "size"])
    overall = float(np.nanmean(err))
    shrunk = (stats["size"] * stats["mean"] + shrinkage * overall) / (stats["size"] + shrinkage)
    lo, hi = shrunk.min(), shrunk.max()
    factor = 1.0 + (shrunk - lo) / (hi - lo + 1e-8)
    w = pd.Series(leagues).map(factor).fillna(1.0).to_numpy()
    return pd.Series(w / w.mean(), index=pd.Series(y).index)


def _shares(series: pd.Series, weights=None) -> dict:
    if weights is None:
        return series.value_counts(normalize=True).to_dict()
    w = pd.Series(np.asarray(weights, dtype=float), index=series.index)
    total = w.groupby(series).sum()
    return (total / total.sum()).to_dict()


def reweighting_summary(regions_train, weights, regions_test) -> dict:
    """Region shares before / after weighting, and the weight spread per region."""
    regions_train = pd.Series(regions_train).reset_index(drop=True)
    weights = pd.Series(np.asarray(weights, dtype=float))
    by_region = []
    for region, w in weights.groupby(regions_train):
        by_region.append({
            "region": region,
            "n_train": int(len(w)),
            "mean_weight": float(w.mean()),
            "max_weight": float(w.max()),
            "weights": [float(v) for v in w],
        })
    return {
        "train_share": _shares(regions_train),
        "weighted_share": _shares(regions_train, weights),
        "test_share": _shares(pd.Series(regions_test)),
        "by_region": sorted(by_region, key=lambda r: -r["n_train"]),
        "max_weight": float(weights.max()),
        "min_weight": float(weights.min()),
        "effective_n": float(weights.sum() ** 2 / (weights ** 2).sum()),
        "n": int(len(weights)),
    }


def _stratified_split(regions, y, test_size: float = 0.30):
    regions = pd.Series(regions).reset_index(drop=True)
    bands = fee_bands(pd.Series(y).reset_index(drop=True))
    key = regions.astype(str) + " | " + bands.astype(str)
    # Cells with fewer than 2 rows cannot be stratified: pool them, and if the
    # pool itself is a singleton, merge it into the largest cell.
    counts = key.map(key.value_counts())
    strat = key.where(counts >= 2, "pooled rare cells")
    if (strat == "pooled rare cells").sum() == 1:
        strat = strat.replace("pooled rare cells", strat.value_counts().index[0])
    tr, te = train_test_split(np.arange(len(regions)), test_size=test_size,
                              random_state=config.RANDOM_SEED, stratify=strat)
    return tr, te, int((counts < 2).sum())


def stratified_indices(regions, y, test_size: float = 0.30):
    """Positional train / test indices of the notebook's Region x fee-band random split."""
    tr, te, _ = _stratified_split(regions, y, test_size)
    return tr, te


def stratified_split_diagnostic(regions, y, seasons, test_size: float = 0.30) -> dict:
    """What the notebook's Region x fee-band stratified random split does.

    It balances region shares between train and test almost perfectly - and in
    doing so puts 2018 transfers in training and 2015 transfers in test, so the
    model is evaluated on seasons it has already seen the future of. Reported
    next to the temporal split so the trade is visible.
    """
    regions = pd.Series(regions).reset_index(drop=True)
    seasons = pd.Series(seasons).reset_index(drop=True)
    tr, te, n_pooled = _stratified_split(regions, y, test_size)
    used = "Region x fee band" + (f" ({n_pooled} rows in singleton cells pooled)" if n_pooled else "")
    holdout = config.HOLDOUT_SEASON

    def season_mix(idx):
        return {int(k): float(v) for k, v in seasons.iloc[idx].value_counts(normalize=True).sort_index().items()}

    temporal_tr = np.where(seasons < holdout)[0]
    temporal_te = np.where(seasons == holdout)[0]
    return {
        "stratifier": used,
        "stratified": {
            "train_share": _shares(regions.iloc[tr]), "test_share": _shares(regions.iloc[te]),
            "train_seasons": season_mix(tr), "test_seasons": season_mix(te),
            "holdout_rows_in_train": int((seasons.iloc[tr] == holdout).sum()),
        },
        "temporal": {
            "train_share": _shares(regions.iloc[temporal_tr]), "test_share": _shares(regions.iloc[temporal_te]),
            "train_seasons": season_mix(temporal_tr), "test_seasons": season_mix(temporal_te),
            "holdout_rows_in_train": 0,
        },
    }


# ---------------------------------------------------------- model evaluation
def _region_rows(table: pd.DataFrame) -> list[dict]:
    cols = ["group", "n", "mean_residual", "residual_ci_low", "residual_ci_high",
            "residual_gap", "gap_ci_low", "gap_ci_high", "gap_ci_level", "gap_significant", "relative_gap",
            "MAE", "mae_ratio", "verdict"]
    return table[cols].to_dict(orient="records")


def evaluate(name: str, family: str, description: str, y_true, y_pred, regions) -> dict:
    card = build_scorecard(name, y_true, y_pred, regions)
    table = group_residual_table(y_true, y_pred, regions)
    return {
        "model": name, "family": family, "description": description,
        "rmse": card.rmse, "mae": card.mae, "r2": card.r2,
        "max_gap": card.max_signed_residual_gap, "max_mae_ratio": card.max_mae_ratio,
        "status": card.status,
        "pred_sd": float(np.std(np.asarray(y_pred, float))),
        "actual_sd": float(np.std(np.asarray(y_true, float))),
        "global_mean_residual": table.attrs["global_mean_residual"],
        "regions": _region_rows(table),
    }


def hierarchical_predict(X_train, y_train, regions_train, X_test, regions_test, weights,
                         min_group: int = HIERARCHY_MIN_GROUP):
    """Global weighted forest plus a small residual forest per large region.

    The notebook fitted the residual models on the global forest's *in-sample*
    residuals, which for a forest are close to zero and say little about the
    held-out error. Out-of-bag residuals are used here instead. Regions below
    ``min_group`` training rows fall back to the global prediction.
    """
    glob = _forest(oob=True, n_estimators=350)
    glob.fit(X_train, y_train, sample_weight=weights)
    resid = np.asarray(y_train, dtype=float) - glob.oob_prediction_
    regions_train = np.asarray(regions_train)
    regions_test = np.asarray(regions_test)
    pred = glob.predict(X_test)
    corrections = {}
    counts = pd.Series(regions_train).value_counts()
    for region in counts[counts >= min_group].index:
        mask = regions_train == region
        local = _forest(min_samples_leaf=8, n_estimators=120)
        local.fit(X_train[mask], resid[mask])
        test_mask = regions_test == region
        if test_mask.any():
            delta = local.predict(X_test[test_mask])
            pred[test_mask] += delta
            corrections[region] = {"n_train": int(mask.sum()), "mean_correction": float(delta.mean())}
        else:
            corrections[region] = {"n_train": int(mask.sum()), "mean_correction": None}
    return pred, corrections


def residual_balancer(oob_pred, y_train, regions_train, test_pred, regions_test,
                      shrinkage: float = BALANCER_SHRINKAGE):
    """Post-processing: shift each region's predictions by its shrunk mean training residual.

    Uses out-of-bag predictions so the correction reflects held-out error. The
    shift is ``mean_residual * n / (n + shrinkage)``: a region with three
    training rows gets almost none of its noisy offset, one with hundreds gets
    nearly all of it. Note it needs the region *at prediction time*, i.e. it
    is explicit disparate treatment - fine for an audit experiment, a legal
    question in deployment. It also optimises the very statistic the verdict
    reads, so its PASS is not independent evidence; ``balancer_stability``
    checks whether the offsets it relies on repeat from season to season.
    """
    resid = pd.Series(np.asarray(y_train, dtype=float) - np.asarray(oob_pred, dtype=float))
    stats = resid.groupby(np.asarray(regions_train)).agg(["mean", "size"])
    correction = stats["mean"] * stats["size"] / (stats["size"] + shrinkage)
    shift = pd.Series(np.asarray(regions_test)).map(correction).fillna(0.0).to_numpy()
    return np.asarray(test_pred, dtype=float) + shift, correction


def balancer_stability(oob_pred, y_train, regions_train, seasons_train, scale: float) -> list[dict]:
    """Each region's mean out-of-bag residual in each training season, in M EUR.

    The balancer assumes a region's offset is a stable property. If the per-
    season offsets swing in sign or size, the correction is chasing noise.
    """
    df = pd.DataFrame({"resid": (np.asarray(y_train, float) - np.asarray(oob_pred, float)) * scale,
                       "region": np.asarray(regions_train), "season": np.asarray(seasons_train)})
    out = []
    for (region, season), cell in df.groupby(["region", "season"]):
        if len(cell) >= config.MIN_REPORTABLE:
            out.append({"region": region, "season": int(season), "n": int(len(cell)),
                        "mean_residual": float(cell["resid"].mean())})
    return out


# ---------------------------------------------------------------- diagnostics
def paradox_grid(df: pd.DataFrame, group_col: str, strata_col: str,
                 min_global: int = SIMPSON_MIN_GLOBAL, min_within: int = SIMPSON_MIN_WITHIN) -> pd.DataFrame:
    """Sign consistency of a group's residual across strata (notebook cell 40).

    For each group with at least ``min_global`` rows, the share of its strata
    cells (each with ``min_within`` rows or more) whose mean residual has the
    same sign as the group's overall mean. Below 0.5 means the overall sign
    reverses in most strata: a *possible* Simpson's paradox.

    Signs of means over six transfers flip on noise, so a flag is also tested:
    ``supported_reversal`` needs the group's overall interval to exclude zero
    (otherwise its sign is not established) and at least one opposite-sign
    cell whose interval excludes zero, Bonferroni-adjusted over the group's
    cells.
    """
    glob = df.groupby(group_col, observed=True)["residual"].agg(["count", "mean"])
    within = (df.groupby([strata_col, group_col], observed=True)["residual"]
              .agg(["count", "mean"]).reset_index())
    within = within[within["count"] >= min_within]
    rows = []
    for g, row in glob.iterrows():
        if row["count"] < min_global:
            continue
        cells = within[within[group_col] == g]
        if cells.empty:
            continue
        share = float((np.sign(cells["mean"]) == np.sign(row["mean"])).mean())
        _, g_lo, g_hi = bootstrap_ci(df.loc[df[group_col] == g, "residual"])
        sign_established = bool(g_lo > 0 or g_hi < 0)
        level = 1 - (1 - config.CONFIDENCE_LEVEL) / len(cells)
        clear_flips = 0
        for _, c in cells.iterrows():
            if np.sign(c["mean"]) == np.sign(row["mean"]):
                continue
            vals = df.loc[(df[group_col] == g) & (df[strata_col] == c[strata_col]), "residual"]
            _, lo, hi = bootstrap_ci(vals, confidence=level)
            clear_flips += int(lo > 0 or hi < 0)
        rows.append({"group_col": group_col, "strata_col": strata_col, "group_value": str(g),
                     "n_global": int(row["count"]), "global_mean_residual": float(row["mean"]),
                     "n_strata": int(len(cells)), "same_sign_share": share,
                     "possible_paradox": share < 0.5,
                     "sign_established": sign_established, "clear_reversals": clear_flips,
                     "supported_reversal": bool(share < 0.5 and sign_established and clear_flips > 0)})
    return pd.DataFrame(rows)


def _quantile_labels(values, q: int = 5) -> pd.Series:
    cats = pd.Series(pd.qcut(np.asarray(values, dtype=float), q=q, duplicates="drop"))
    labels = [f"Q{i + 1} {max(iv.left, 0):.0f}-{iv.right:.0f} M€" for i, iv in enumerate(cats.cat.categories)]
    return pd.Series(cats.cat.rename_categories(labels).astype(str).to_numpy(),
                     index=getattr(values, "index", None))


def simpson_analysis(frame: pd.DataFrame) -> dict:
    # No stratifier built from the actual fee: residual = predicted - actual, so
    # within the cheapest actual-fee band almost every residual is positive and
    # within the dearest almost every one negative, by regression to the mean.
    # A "reversal" across actual-fee strata is mechanical, not a finding.
    pairs = [("Region", "Predicted fee"), ("Region", "League tier"),
             ("Age", "Predicted fee"), ("Position", "Predicted fee"), ("League tier", "Predicted fee")]
    grids = [paradox_grid(frame, g, s) for g, s in pairs]
    detail = pd.concat([g for g in grids if not g.empty], ignore_index=True)
    rate = detail.groupby(["group_col", "strata_col"])["possible_paradox"].mean().reset_index()

    heat = (frame.groupby(["Region", "Predicted fee"], observed=True)["residual"]
            .agg(["mean", "count"]).reset_index())
    return {
        "pairs": [{"group": g, "strata": s} for g, s in pairs],
        "flag_rate": rate.to_dict(orient="records"),
        "detail": detail.to_dict(orient="records"),
        "heatmap": heat.rename(columns={"Predicted fee": "strata", "mean": "mean_residual",
                                        "count": "n"}).to_dict(orient="records"),
        "min_global": SIMPSON_MIN_GLOBAL, "min_within": SIMPSON_MIN_WITHIN,
    }


def calibration_by_bin(y_true, y_pred, regions, q: int = 5) -> list[dict]:
    """Mean predicted vs mean actual per predicted-fee quintile, overall and per conclusive region.

    Each point carries a BCa interval on its mean actual fee, so a region's
    curve leaving the diagonal can be told from six transfers' worth of noise.
    """
    df = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_pred, float),
                       "region": np.asarray(regions)})
    df["bin"] = pd.qcut(df["p"], q=q, labels=False, duplicates="drop")
    rows = []
    big = df["region"].value_counts()
    big = big[big >= config.MIN_SUPPORT].index
    for label, sub in [("All", df)] + [(r, df[df["region"] == r]) for r in big]:
        for b, cell in sub.groupby("bin"):
            _, lo, hi = bootstrap_ci(cell["y"])
            rows.append({"group": label, "bin": int(b), "n": int(len(cell)),
                         "mean_pred": float(cell["p"].mean()), "mean_actual": float(cell["y"].mean()),
                         "actual_ci_low": lo, "actual_ci_high": hi})
    return rows


def linear_recalibration(oob_pred, y_train) -> tuple[float, float]:
    """``(intercept, slope)`` of ``y ~ a + b * f_oob(x)`` on the training seasons (deflated units).

    A forest pulls predictions toward the middle: cheap transfers over-priced,
    dear ones under-priced, for every region alike. Regressing the actual
    (deflated) fee on the out-of-bag prediction measures that slope without
    touching the holdout; applying ``a + b * f(x)`` stretches predictions back
    out. It is region-blind, so unlike the balancer it treats every player by
    the same rule.
    """
    b, a = np.polyfit(np.asarray(oob_pred, float), np.asarray(y_train, float), 1)
    return float(a), float(b)


# ---------------------------------------------------------------- uncertainty
def conformal_by_region(oob_pred, y_train_def, deflated_test_pred, scale_test, y_test, regions_test,
                        levels=(0.8, 0.9)) -> dict:
    """Relative-error split-conformal intervals (``fta.conformal``) from out-of-bag predictions.

    Coverage is reported overall, per region and per predicted-fee quintile:
    a fair interval keeps its promise for every region *and* every price band.
    """
    from fta.conformal import conformal_quantile, coverage_by_band, relative_interval, relative_scores

    scores = relative_scores(y_train_def, oob_pred)
    out = {"levels": [], "score": "relative |y - f(x)| / f(x)"}
    y_test = np.asarray(y_test, float)
    regions_test = np.asarray(regions_test)
    band = pd.qcut(deflated_test_pred, 5, labels=False, duplicates="drop")
    for level in levels:
        radius = conformal_quantile(scores, level)
        lo, hi = relative_interval(deflated_test_pred, radius, scale_test)
        covered = (y_test >= lo) & (y_test <= hi)
        per_region = []
        for region in pd.unique(regions_test):
            m = regions_test == region
            per_region.append({"region": region, "n": int(m.sum()), "coverage": float(covered[m].mean()),
                               "mean_width": float((hi - lo)[m].mean())})
        out["levels"].append({"level": level, "radius_relative": radius,
                              "coverage": float(covered.mean()),
                              "mean_width": float((hi - lo).mean()),
                              "by_region": sorted(per_region, key=lambda r: -r["n"]),
                              "by_band": coverage_by_band(y_test, lo, hi, band)})
    order = np.argsort(deflated_test_pred)
    radius = out["levels"][-1]["radius_relative"]
    lo, hi = relative_interval(deflated_test_pred, radius, scale_test)
    out["ranked"] = {
        "level": levels[-1],
        "pred": (deflated_test_pred * scale_test)[order].tolist(),
        "low": lo[order].tolist(),
        "high": hi[order].tolist(),
        "actual": y_test[order].tolist(),
        "region": regions_test[order].tolist(),
    }
    return out


# ------------------------------------------------------------- counterfactual
def _shadow_fit(X_train, y_train, regions_train, X_test, regions_test, scale, known, reference, seeds):
    def with_regions(X, regions):
        dummies = pd.get_dummies(pd.Categorical(np.asarray(regions), categories=known), prefix="Region")
        dummies.index = X.index
        return pd.concat([X, dummies.astype(float)], axis=1)

    X_tr = with_regions(X_train, regions_train)
    X_orig = with_regions(X_test, regions_test)
    X_swap = with_regions(X_test, np.full(len(X_test), reference))
    premiums, importance = [], []
    for seed in seeds:
        # Every split may consider every column, so the region dummies are not
        # starved by max_features="sqrt" (3 of 20 columns per split).
        shadow = RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=2,
                                       random_state=seed, n_jobs=-1).fit(X_tr, y_train)
        premiums.append((shadow.predict(X_swap) - shadow.predict(X_orig)) * scale)
        importance.append(sum(v for c, v in zip(X_tr.columns, shadow.feature_importances_)
                              if c.startswith("Region_")))
    premiums = np.asarray(premiums)
    return premiums.mean(axis=0), premiums.std(axis=0), float(np.mean(importance)), shadow, X_tr.columns


def _shadow_table(names, regions, premium, seed_sd):
    rows = pd.DataFrame({"name": names, "region": regions, "premium": premium, "seed_sd": seed_sd})
    table = group_residual_table(np.zeros(len(rows)), rows["premium"].to_numpy(), rows["region"].to_numpy())
    return rows, [{"region": r["group"], "n": r["n"], "mean_premium": r["mean_residual"],
                   "ci_low": r["residual_ci_low"], "ci_high": r["residual_ci_high"],
                   "verdict": r["verdict"]} for r in table.to_dict(orient="records")]


def shadow_counterfactual(X_train, y_train, regions_train, X_test, regions_test, scale_test,
                          names_test, reference: str = REFERENCE_REGION,
                          seeds=SHADOW_SEEDS) -> dict:
    """Train region-aware forests and swap every non-reference player to ``reference``.

    The audited model never sees Region, so swapping it changes nothing by
    construction. A "shadow" model that *is* allowed to see Region shows how
    much a model trained on this history would pay for origin alone.

    Two shadows answer two questions. The *direct* shadow keeps every input,
    so wage, reputation and market context have already absorbed whatever
    region information they carry: its premium is what is left for region
    once those proxies have spoken, a lower bound. The *total* shadow keeps
    only the football profile (``SHADOW_CORE``) plus region, so region also
    stands in for those proxies. Each is averaged over ``seeds`` forests and
    reports the seed-to-seed spread per player. The swap still produces
    profiles that may not occur in the data (a West European label on a
    player from a Brazilian club), so these are model counterfactuals, not
    market ones.
    """
    known = sorted(pd.unique(np.asarray(regions_train)))
    regions_test = np.asarray(regions_test)
    mask = (regions_test != reference) & np.isin(regions_test, known)
    scale = np.asarray(scale_test)[mask]
    names = np.asarray(names_test)[mask]
    out = {"reference": reference, "seeds": list(seeds), "core_features": list(SHADOW_CORE)}
    for key, cols in (("direct", list(X_train.columns)), ("total", [c for c in SHADOW_CORE if c in X_train.columns])):
        premium, sd, imp, shadow, columns = _shadow_fit(
            X_train[cols], y_train, regions_train, X_test[cols][mask], regions_test[mask], scale, known,
            reference, seeds)
        rows, by_region = _shadow_table(names, regions_test[mask], premium, sd)
        out[key] = {
            "players": rows.to_dict(orient="records"),
            "by_region": by_region,
            "mean_premium": float(premium.mean()) if len(premium) else None,
            "mean_seed_sd": float(sd.mean()) if len(sd) else None,
            "region_importance": imp,
            "region_feature_importance": {c.replace("Region_", ""): float(v)
                                          for c, v in zip(columns, shadow.feature_importances_)
                                          if c.startswith("Region_")},
        }
    # Back-compatible top level: the direct shadow.
    out.update({k: out["direct"][k] for k in ("players", "by_region", "mean_premium",
                                               "region_feature_importance")})
    return out


# ------------------------------------------------------------- explainability
def shap_summary(model, X_test, scale_test, regions_test, background) -> dict:
    """Interventional SHAP against a training background, per feature and per feature group.

    Without background data TreeExplainer uses the path-dependent algorithm,
    which splits credit among correlated inputs (overall and potential; wage and
    reputation) according to the trees' split order. The interventional
    algorithm with a sample of training rows as the background answers a
    clearer question: how far does this input move the prediction from the
    training average? Correlated inputs are also summed into ``FEATURE_GROUPS``,
    whose totals are stable however the credit is split inside a group.
    """
    import shap

    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    values = np.asarray(explainer.shap_values(X_test, check_additivity=False)) * np.asarray(scale_test)[:, None]
    feats = list(X_test.columns)
    ranks = X_test.rank(pct=True).to_numpy()
    mean_abs = np.abs(values).mean(axis=0)
    order = list(np.argsort(-mean_abs))
    regions_test = np.asarray(regions_test)
    groups = {g: [feats.index(f) for f in fs if f in feats] for g, fs in FEATURE_GROUPS.items()}
    groups = {g: idx for g, idx in groups.items() if idx}
    group_vals = {g: values[:, idx].sum(axis=1) for g, idx in groups.items()}
    by_region = []
    for region in pd.unique(regions_test):
        m = regions_test == region
        if m.sum() < config.MIN_REPORTABLE:
            continue
        by_region.append({"region": region, "n": int(m.sum()),
                          "mean_shap": {f: float(values[m, j].mean()) for j, f in enumerate(feats)},
                          "mean_group_shap": {g: float(v[m].mean()) for g, v in group_vals.items()}})
    return {
        "method": "interventional, background = 100 training rows",
        "features": [feats[j] for j in order],
        "mean_abs": [float(mean_abs[j]) for j in order],
        "beeswarm": [{"feature": feats[j], "shap": values[:, j].round(4).tolist(),
                      "value_rank": ranks[:, j].round(3).tolist()} for j in order],
        "groups": {g: {"features": [feats[j] for j in idx], "mean_abs": float(np.abs(group_vals[g]).mean())}
                   for g, idx in groups.items()},
        "by_region": sorted(by_region, key=lambda r: -r["n"]),
    }


def ale_curve(model, X, feature: str, n_bins: int = ALE_BINS):
    """First-order accumulated local effects of ``feature`` (Apley & Zhu), centred.

    PDP and ICE sweep a feature across its whole range with everything else
    fixed, so they score players who cannot exist (a potential below the
    current rating, a 19-year-old with a veteran's reputation). ALE only moves
    each row within its own quantile bin, where the other inputs are still
    realistic, and accumulates those local differences.
    """
    x = X[feature].to_numpy(dtype=float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return edges.tolist(), [0.0] * len(edges), [len(x)]
    bins = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
    effects, counts = [], []
    for k in range(len(edges) - 1):
        rows = X[bins == k]
        counts.append(int(len(rows)))
        if rows.empty:
            effects.append(0.0)
            continue
        lo, hi = rows.copy(), rows.copy()
        lo[feature], hi[feature] = edges[k], edges[k + 1]
        effects.append(float(np.mean(model.predict(hi) - model.predict(lo))))
    ale = np.concatenate([[0.0], np.cumsum(effects)])
    centres = (ale[:-1] + ale[1:]) / 2
    ale = ale - np.average(centres, weights=np.maximum(counts, 1))
    return edges.tolist(), ale.tolist(), counts


def ale_summary(model, X, scale: float, features=PDP_FEATURES) -> list[dict]:
    """ALE curves in M EUR at the holdout's fee scale, over the training and holdout rows given."""
    out = []
    for feat in features:
        grid, ale, counts = ale_curve(model, X, feat)
        out.append({"feature": feat, "grid": grid, "ale": [v * scale for v in ale], "n": counts})
    return out


# -------------------------------------------------------------------- driver
def _analysis_frame(featured, idx, y, pred, regions) -> pd.DataFrame:
    sub = featured.loc[idx]
    frame = pd.DataFrame({"Region": np.asarray(regions), "residual": np.asarray(pred) - np.asarray(y),
                          "y": np.asarray(y), "pred": np.asarray(pred)}, index=idx)
    frame["Predicted fee"] = _quantile_labels(frame["pred"]).to_numpy()
    frame["Age"] = pd.cut(sub["Age_Feature"], bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True).astype(str)
    frame["Position"] = sub["Position_Feature"].map(POSITION_LABELS).fillna("Other")
    tier = pd.qcut(sub["league_median_fee_to"].rank(method="first"), q=3,
                   labels=["Low-fee leagues", "Mid-fee leagues", "High-fee leagues"])
    frame["League tier"] = tier.astype(str)
    return frame


def run_all(featured: pd.DataFrame, X: pd.DataFrame, split, agg) -> dict:
    """Every technique, on the audit's pipeline. Returns a JSON-ready payload."""
    tr, te = split.train_idx, split.test_idx
    y_raw = featured["Transfer_fee_in_mln"].astype(float)
    seasons = featured["Season_transferred"]
    regions = featured["Region"]
    X_tr, X_te = X.loc[tr], X.loc[te]
    y_tr_def = agg.deflate(y_raw.loc[tr], seasons.loc[tr])
    y_te = y_raw.loc[te].to_numpy()
    reg_tr, reg_te = regions.loc[tr].to_numpy(), regions.loc[te].to_numpy()
    scale_te = agg.reflate(np.ones(len(te)), seasons.loc[te]).to_numpy()

    def reflate(pred):
        return np.asarray(pred) * scale_te

    # ---- pre-processing
    w_freq = inverse_frequency_weights(reg_tr, y_tr_def.to_numpy())
    w_league = league_error_weights(X_tr.to_numpy(), y_tr_def.to_numpy(),
                                    featured.loc[tr, "league_key_from"].astype(str).to_numpy(),
                                    seasons.loc[tr].to_numpy())

    # ---- models
    primary = _forest(oob=True)
    primary.fit(X_tr, y_tr_def)
    primary_pred = reflate(primary.predict(X_te))

    variants = []

    def add(name, family, desc, pred):
        variants.append(evaluate(name, family, desc, y_te, pred, reg_te))

    add("rf_season_deflated", "Primary", "The audited model: 300 trees, min_samples_leaf=2, no weights.",
        primary_pred)
    std = _forest(min_samples_leaf=1).fit(X_tr, y_tr_def)
    add("rf_standard", "In-processing", "Unregularised forest, min_samples_leaf=1, no weights.",
        reflate(std.predict(X_te)))
    wtd = _forest(min_samples_leaf=2).fit(X_tr, y_tr_def, sample_weight=w_freq.to_numpy())
    add("rf_weighted", "Pre-processing",
        f"Inverse-frequency weights over Region x fee band; regions under {config.MIN_SUPPORT} rows pooled, "
        f"weights capped at {WEIGHT_CAP:.0f}x.", reflate(wtd.predict(X_te)))
    lw = _forest(min_samples_leaf=2).fit(X_tr, y_tr_def, sample_weight=w_league.to_numpy())
    add("rf_league_error_weighted", "Pre-processing",
        "Weights 1-2 by each selling league's rolling-origin error, shrunk toward the overall error.",
        reflate(lw.predict(X_te)))
    cons = _forest(min_samples_leaf=5).fit(X_tr, y_tr_def)
    add("rf_conservative", "Tuning", "Regularised forest, min_samples_leaf=5 (a tuning choice, not a fairness "
        "method).",
        reflate(cons.predict(X_te)))
    hier_pred, hier_corr = hierarchical_predict(X_tr, y_tr_def.to_numpy(), reg_tr, X_te, reg_te,
                                                w_freq.to_numpy())
    add("hierarchical", "In-processing",
        f"Weighted global forest + residual forest per region with n ≥ {HIERARCHY_MIN_GROUP}.",
        reflate(hier_pred))
    bal_pred, bal_corr = residual_balancer(primary.oob_prediction_, y_tr_def, reg_tr,
                                           primary.predict(X_te), reg_te)
    add("residual_balancer", "Post-processing",
        f"Primary model, shifted by each region's out-of-bag training residual, shrunk by n / (n + "
        f"{BALANCER_SHRINKAGE}).", reflate(bal_pred))

    rec_a, rec_b = linear_recalibration(primary.oob_prediction_, y_tr_def.to_numpy())
    rec_pred = np.clip(rec_a + rec_b * primary.predict(X_te), 0, None)
    add("recalibrated", "Post-processing",
        f"Primary model, stretched by a region-blind linear recalibration fitted on out-of-bag predictions "
        f"(slope {rec_b:.2f}).", reflate(rec_pred))

    # ---- diagnostics on the primary model
    frame = _analysis_frame(featured, te, y_te, primary_pred, reg_te)

    holdout_scale = float(np.median(scale_te))
    return {
        "pipeline": {
            "train_seasons": list(config.TRAIN_SEASONS), "holdout_season": config.HOLDOUT_SEASON,
            "n_train": int(len(tr)), "n_test": int(len(te)), "target": "season-deflated fee",
            "features": list(X.columns), "holdout_scale_meur": holdout_scale,
        },
        "reweighting": {
            "inverse_frequency": reweighting_summary(reg_tr, w_freq, reg_te),
            "league_error": reweighting_summary(reg_tr, w_league, reg_te),
        },
        "stratified_split": stratified_split_diagnostic(regions, y_raw, seasons),
        "models": variants,
        "hierarchical_corrections": hier_corr,
        "balancer_corrections": {k: float(v) * holdout_scale for k, v in bal_corr.items()},
        "balancer_stability": balancer_stability(primary.oob_prediction_, y_tr_def, reg_tr,
                                                 seasons.loc[tr].to_numpy(), holdout_scale),
        "simpson": simpson_analysis(frame),
        "calibration": calibration_by_bin(y_te, primary_pred, reg_te),
        "recalibration": {"intercept": rec_a, "slope": rec_b},
        "conformal": conformal_by_region(primary.oob_prediction_, y_tr_def.to_numpy(), primary.predict(X_te),
                                         scale_te, y_te, reg_te),
        "shadow": shadow_counterfactual(X_tr, y_tr_def, reg_tr, X_te, reg_te, scale_te,
                                        featured.loc[te, "Name"].to_numpy()),
        "shap": shap_summary(primary, X_te, scale_te, reg_te,
                             X_tr.sample(min(100, len(X_tr)), random_state=config.RANDOM_SEED)),
        "ale": ale_summary(primary, pd.concat([X_tr, X_te]), holdout_scale),
        "conclusive_label": CONCLUSIVE,
    }
