#!/usr/bin/env python
"""Choose the feature set, target and model without looking at the holdout season.

Rolling-origin cross-validation inside the training seasons only:

    fold 1: train 2015        -> validate 2016
    fold 2: train 2015, 2016  -> validate 2017

The 2018 holdout is never loaded into a fit or a score here. Season medians
for deflation are refitted on each fold's training seasons. League and club
strength are as-of features (strictly earlier seasons), so they need no refit.

    python scripts/select_model.py

Writes ``results/model_selection.csv``: mean validation MAE / RMSE, the
paired standard error of each candidate's MAE against the best, whether it is
within one SE (a statistical tie), the largest gap between a well-supported
region and the rest, and which candidate the one-SE rule selects (smallest
gap among the ties). Run separately for the feature stage and the model stage.

Reading it (see the README): the market-context features (selling league,
buying and selling club, all as-of) and pre-window status (reputation, wage,
loan) are what cut CV error from the ten factors; xG/xA proxies, FIFA face
stats and a log target do not help. Extra trees score about 1% better than the
forest, within the spread between folds, so the primary model stays a random
forest: its out-of-bag residuals are what the explorer's conformal interval is
built from.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fta import config  # noqa: E402
from fta.features import FoldSafeAggregates  # noqa: E402
from fta.pipeline import FEATURE_SETS, build_dataset  # noqa: E402

FOLDS = [((2015,), 2016), ((2015, 2016), 2017)]
NATIONALITY_INPUTS = {"Passport_Premium", "Home_Nation_Transfer"}
SEED = config.RANDOM_SEED
TEN = FEATURE_SETS["ten"]
EXT = FEATURE_SETS["extended"]

CANDIDATE_FEATURES = {
    "ten": TEN,
    "ten - Passport_Premium": [f for f in TEN if f != "Passport_Premium"],
    "ten + market context": TEN + ["Selling_League_Strength", "Buying_Club_Strength", "Selling_Club_Strength"],
    "extended": EXT,
    "extended + Passport_Premium": EXT + ["Passport_Premium"],
    "extended + face stats": FEATURE_SETS["extended_face"],
    "extended - Intl_Reputation": [f for f in EXT if f != "Intl_Reputation"],
    "extended - Log_Wage": [f for f in EXT if f != "Log_Wage"],
}
MODELS = {
    "rf (primary)": lambda: RandomForestRegressor(300, max_features="sqrt", min_samples_leaf=2,
                                                  random_state=SEED, n_jobs=-1),
    "rf leaf5": lambda: RandomForestRegressor(300, max_features=0.33, min_samples_leaf=5,
                                              random_state=SEED, n_jobs=-1),
    "extra trees": lambda: ExtraTreesRegressor(300, max_features=0.5, min_samples_leaf=3,
                                               random_state=SEED, n_jobs=-1),
    "hist gradient boosting": lambda: HistGradientBoostingRegressor(
        learning_rate=0.04, max_iter=400, max_leaf_nodes=12, min_samples_leaf=15,
        l2_regularization=1.0, random_state=SEED),
}


def cv_score(train: pd.DataFrame, features, make_model, target: str) -> dict:
    seasons = train["Season_transferred"]
    y = train["Transfer_fee_in_mln"].astype(float)
    folds, abs_err, resid_all, region_all = [], [], [], []
    for fit_seasons, val_season in FOLDS:
        fit, val = seasons.isin(fit_seasons), seasons == val_season
        agg = FoldSafeAggregates().fit(train.loc[fit], league_col="league_key_to")
        X = train[features].astype(float)
        X = X.fillna(X.loc[fit].median())
        y_def = agg.deflate(y.loc[fit], seasons.loc[fit])
        model = make_model()
        if target == "log":
            model.fit(X.loc[fit], np.log(y_def))
            # Duan smearing: exp(E[log y]) is the median, not the mean.
            smear = float(np.mean(np.exp(np.log(y_def) - model.predict(X.loc[fit]))))
            pred_def = np.exp(model.predict(X.loc[val])) * smear
        else:
            model.fit(X.loc[fit], y_def)
            pred_def = model.predict(X.loc[val])
        pred = agg.reflate(pred_def, seasons.loc[val]).to_numpy()
        resid = pred - y.loc[val].to_numpy()
        abs_err.append(np.abs(resid))
        resid_all.append(resid)
        region_all.append(train.loc[val, "Region"].to_numpy())
        by_region = pd.Series(resid).groupby(train.loc[val, "Region"].to_numpy()).agg(["mean", "size"])
        supported = by_region[by_region["size"] >= config.MIN_SUPPORT]
        folds.append({
            "mae": float(np.mean(np.abs(resid))),
            "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "max_region_gap": float((supported["mean"] - resid.mean()).abs().max()) if len(supported) else np.nan,
        })
    out = pd.DataFrame(folds)
    return {"cv_mae": out["mae"].mean(), "cv_rmse": out["rmse"].mean(),
            "cv_max_region_gap": out["max_region_gap"].mean(),
            "fold_mae": " / ".join(f"{v:.2f}" for v in out["mae"]),
            "_abs_err": np.concatenate(abs_err),
            "_resid": np.concatenate(resid_all), "_region": np.concatenate(region_all)}


def one_se_rule(rows: list[dict]) -> pd.DataFrame:
    """Mark candidates within one paired standard error of the best, and pick one.

    Two folds cannot give a usable fold-to-fold standard error, so the SE is
    taken over the ~390 validation transfers instead: for each candidate, the
    per-transfer difference in absolute error against the best candidate,
    whose mean has SE sd / sqrt(n). Every candidate within one SE of the best
    is statistically tied on accuracy; among those, the one with the smallest
    gap between a well-supported region and the rest is selected. Accuracy
    decides only when it can; fairness breaks the tie. ``shipped`` marks the
    configuration the audited model uses, so a disagreement with ``selected``
    is visible rather than silently resolved.
    """
    best = min(rows, key=lambda r: r["cv_mae"])
    for r in rows:
        d = r["_abs_err"] - best["_abs_err"]
        r["mae_se_vs_best"] = float(d.std(ddof=1) / np.sqrt(len(d))) if r is not best else 0.0
        r["within_1se"] = bool(r["cv_mae"] - best["cv_mae"] <= max(r["mae_se_vs_best"], 1e-12))
        resid, region = r["_resid"], r["_region"]
        gaps = [abs(resid[region == g].mean() - resid[region != g].mean())
                for g in np.unique(region) if (region == g).sum() >= config.MIN_SUPPORT]
        r["cv_gap_vs_rest"] = float(max(gaps)) if gaps else np.nan
    for r in rows:
        # Policy guard: a candidate that adds a nationality-derived input to the
        # audited model is never auto-selected. It is still scored and shown, and
        # adopting it is a recorded decision, not a CV outcome.
        r["eligible"] = not (set(r.get("_feats", ())) & NATIONALITY_INPUTS - set(EXT))
    tied = [r for r in rows if r["within_1se"] and r["eligible"]]
    pick = min(tied, key=lambda r: r["cv_gap_vs_rest"])
    for r in rows:
        r["selected"] = r is pick
        r["shipped"] = r["features"] == "extended" and r["model"] == "rf (primary)" and r["target"] == "deflated"
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    df, _, split, _ = build_dataset("extended_face")
    train = df.loc[split.train_idx]  # the holdout season is dropped here, before anything is fitted

    feature_rows = [{"stage": "features", "features": name, "model": "rf (primary)", "target": "deflated",
                     "n_features": len(feats), "_feats": tuple(feats),
                     **cv_score(train, feats, MODELS["rf (primary)"], "deflated")}
                    for name, feats in CANDIDATE_FEATURES.items()]
    # The model stage re-uses the primary forest's scores on the extended set.
    model_rows = [{**next(r for r in feature_rows if r["features"] == "extended"), "stage": "model"}]
    for mname, make in MODELS.items():
        for target in ("deflated", "log"):
            if mname == "rf (primary)" and target == "deflated":
                continue  # already scored above
            model_rows.append({"stage": "model", "features": "extended", "model": mname, "target": target,
                               "n_features": len(EXT), "_feats": tuple(EXT), **cv_score(train, EXT, make, target)})

    table = pd.concat([one_se_rule(feature_rows), one_se_rule(model_rows)], ignore_index=True)
    (REPO_ROOT / "results").mkdir(exist_ok=True)
    table.to_csv(REPO_ROOT / "results" / "model_selection.csv", index=False)
    cols = ["stage", "features", "model", "target", "cv_mae", "mae_se_vs_best", "within_1se",
            "cv_gap_vs_rest", "eligible", "selected", "shipped"]
    with pd.option_context("display.width", 160):
        print(table[cols].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
