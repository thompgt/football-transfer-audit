#!/usr/bin/env python
"""Choose the feature set, target and model without looking at the holdout season.

Rolling-origin cross-validation inside the training seasons only:

    fold 1: train 2015        -> validate 2016
    fold 2: train 2015, 2016  -> validate 2017

The 2018 holdout is never loaded into a fit or a score here. Season medians
for deflation are refitted on each fold's training seasons. League and club
strength are as-of features (strictly earlier seasons), so they need no refit.

    python scripts/select_model.py

Writes ``results/model_selection.csv``: mean validation MAE / RMSE and the
largest gap between a well-supported region's mean residual and the overall
mean, for every candidate.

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
    folds = []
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
            "fold_mae": " / ".join(f"{v:.2f}" for v in out["mae"])}


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    df, _, split, _ = build_dataset("extended_face")
    train = df.loc[split.train_idx]  # the holdout season is dropped here, before anything is fitted

    rows = []
    for name, feats in CANDIDATE_FEATURES.items():
        rows.append({"stage": "features", "features": name, "model": "rf (primary)", "target": "deflated",
                     **cv_score(train, feats, MODELS["rf (primary)"], "deflated")})
    for mname, make in MODELS.items():
        for target in ("deflated", "log"):
            if mname == "rf (primary)" and target == "deflated":
                continue  # already scored above
            rows.append({"stage": "model", "features": "extended", "model": mname, "target": target,
                         **cv_score(train, EXT, make, target)})

    table = pd.DataFrame(rows)
    (REPO_ROOT / "results").mkdir(exist_ok=True)
    table.to_csv(REPO_ROOT / "results" / "model_selection.csv", index=False)
    with pd.option_context("display.width", 160):
        print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
