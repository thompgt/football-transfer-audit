"""Model layer for the interactive audit explorer (``app/``).

The UI must not invent its own pipeline, so everything here reuses the same
join, temporal split, fold-safe aggregates and season-deflated Random Forest as
``scripts/run_audit.py`` (model ``rf_season_deflated``). On top of that it adds
the three things an interactive view needs and the batch scripts do not:

* a **prediction interval** for every fee, so the UI never shows a bare point
  estimate. It is a split-conformal interval built from the forest's
  out-of-bag residuals on the training seasons, and its empirical coverage on
  the held-out season is reported next to it rather than assumed;
* per-row **SHAP** contributions converted back to millions of euros;
* **counterfactuals** that change only a player's nationality and recompute
  the two features that depend on it.

Building the dataset takes ~15 s, so ``load_or_build`` caches the fitted
explorer on disk, keyed on the data archives and this package's source.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from fta import config
from fta.data import RATINGS_ZIP, REPO_ROOT, TRANSFERS_ZIP, load_fifa, load_transfers
from fta.features import (
    LEAGUE_TO_COUNTRY,
    TEN_FACTORS,
    TOP_NATIONS,
    FoldSafeAggregates,
    TemporalSplit,
    build_ten_factors,
    temporal_split,
)
from fta.matching import strict_join
from fta.regions import to_region

DEFAULT_CACHE_DIR = REPO_ROOT / ".cache"
INTERVAL_LEVEL = 0.80


def build_dataset():
    """Join, split and engineer features without leaking the holdout season.

    Returns ``(df, X, split, agg)``: the matched transfers with every engineered
    column, the ten-factor matrix (missing values filled with training-fold
    medians), the temporal split, and the fitted fold-safe aggregates.
    """
    transfers = load_transfers()
    fifa = load_fifa()

    seasons = list(config.TRAIN_SEASONS) + [config.HOLDOUT_SEASON]
    transfers = transfers[transfers["Season_transferred"].isin(seasons)].copy()
    transfers = transfers.dropna(subset=["Transfer_fee", "Name"])
    transfers = transfers[transfers["Age"] > 0]
    transfers["Transfer_fee_in_mln"] = transfers["Transfer_fee"] / 1e6
    transfers = transfers.reset_index(drop=True)

    matched = strict_join(transfers, fifa)
    matched["Region"] = matched["Nationality"].map(to_region)
    df = matched[matched["match_tier"] != "unmatched"].reset_index(drop=True)

    split = temporal_split(df["Season_transferred"])
    agg = FoldSafeAggregates().fit(df.loc[split.train_idx])
    df = build_ten_factors(agg.transform(df))

    X = df[TEN_FACTORS].astype(float)
    X = X.fillna(X.loc[split.train_idx].median())
    return df, X, split, agg


@dataclass
class Explorer:
    """Everything the UI needs, fitted once."""

    df: pd.DataFrame
    X: pd.DataFrame
    split: TemporalSplit
    agg: FoldSafeAggregates
    model: RandomForestRegressor
    interval_halfwidth: float  # in season-deflated units
    interval_level: float
    holdout_coverage: float
    holdout_pred: np.ndarray = field(repr=False)

    # ----------------------------------------------------------- helpers
    def season_scale(self, seasons) -> np.ndarray:
        """Training-fold median fee for each season; the deflation divisor."""
        scale = pd.Series(np.asarray(seasons)).map(self.agg.season_median_).fillna(self.agg.global_median_)
        return scale.to_numpy(dtype=float)

    def predict(self, X_rows: pd.DataFrame, seasons) -> np.ndarray:
        """Predicted fee in millions of euros."""
        return self.model.predict(X_rows[TEN_FACTORS]) * self.season_scale(seasons)

    def predict_interval(self, X_rows: pd.DataFrame, seasons):
        """``(point, low, high)`` in millions of euros. Fees cannot go below zero."""
        deflated = self.model.predict(X_rows[TEN_FACTORS])
        scale = self.season_scale(seasons)
        low = np.clip(deflated - self.interval_halfwidth, 0, None) * scale
        high = (deflated + self.interval_halfwidth) * scale
        return deflated * scale, low, high

    def is_holdout(self, idx) -> bool:
        return idx in self.split.test_idx

    def players(self) -> pd.DataFrame:
        """One row per matched transfer, for pickers and tables."""
        cols = ["Name", "Season_transferred", "Team_from", "Team_to", "League_to",
                "Nationality", "Region", "Transfer_fee_in_mln", "match_tier"]
        out = self.df[cols].copy()
        out["split"] = np.where(out.index.isin(self.split.test_idx), "holdout", "train")
        return out

    # -------------------------------------------------------------- SHAP
    def shap_explainer(self):
        """A TreeExplainer for the fitted forest, built once (~2 s) and reused."""
        cached = self.__dict__.get("_shap_explainer")
        if cached is None:
            import shap

            cached = shap.TreeExplainer(self.model)
            self.__dict__["_shap_explainer"] = cached
        return cached

    def __getstate__(self):
        # The explainer is cheap to rebuild relative to its size on disk.
        state = dict(self.__dict__)
        state.pop("_shap_explainer", None)
        return state

    def shap_contributions(self, X_rows: pd.DataFrame, seasons):
        """SHAP values in millions of euros, plus the base value per row.

        The model predicts the deflated fee, and reflation is a per-row
        multiplication, so scaling SHAP values by the same factor keeps them
        additive: ``base + sum(contributions) == predicted fee``.
        """
        explainer = self.shap_explainer()
        values = np.asarray(explainer.shap_values(X_rows[TEN_FACTORS]))
        scale = self.season_scale(seasons)
        base = float(np.ravel(explainer.expected_value)[0])
        contribs = pd.DataFrame(values * scale[:, None], columns=TEN_FACTORS, index=X_rows.index)
        return contribs, base * scale

    # ---------------------------------------------------- counterfactuals
    @staticmethod
    def nationality_features(row: pd.Series, nationality: str) -> pd.Series:
        """The ten factors for ``row`` as if the player held ``nationality``.

        Only ``Passport_Premium`` and ``Home_Nation_Transfer`` are functions of
        nationality in this model; every ability, age, contract and league input
        is held fixed. Nationality can still reach the model indirectly (through
        the buying league, for example) - that channel is what the proxy-leakage
        test measures, and a counterfactual on explicit features cannot see it.
        """
        out = row[TEN_FACTORS].astype(float).copy()
        out["Passport_Premium"] = float(nationality in TOP_NATIONS)
        out["Home_Nation_Transfer"] = float(LEAGUE_TO_COUNTRY.get(row["League_to"]) == nationality)
        return out

    def passport_flip_effect(self) -> pd.DataFrame:
        """For each held-out transfer: predicted fee with the passport flag on vs off."""
        idx = self.split.test_idx
        X_on = self.X.loc[idx].copy()
        X_off = self.X.loc[idx].copy()
        X_on["Passport_Premium"] = 1.0
        X_off["Passport_Premium"] = 0.0
        seasons = self.df.loc[idx, "Season_transferred"]
        out = self.df.loc[idx, ["Name", "Nationality", "Region", "Passport_Premium"]].copy()
        out["fee_with_flag"] = self.predict(X_on, seasons)
        out["fee_without_flag"] = self.predict(X_off, seasons)
        out["flag_effect"] = out["fee_with_flag"] - out["fee_without_flag"]
        return out


def fit_explorer(interval_level: float = INTERVAL_LEVEL) -> Explorer:
    df, X, split, agg = build_dataset()
    y_raw = df["Transfer_fee_in_mln"].astype(float)
    seasons = df["Season_transferred"]

    y_train = agg.deflate(y_raw.loc[split.train_idx], seasons.loc[split.train_idx])
    # Same hyperparameters and seed as run_audit.py's rf_season_deflated.
    # oob_score only adds the out-of-bag predictions; it does not change the
    # fitted trees or their predictions.
    model = RandomForestRegressor(
        n_estimators=300, max_features="sqrt", min_samples_leaf=2,
        random_state=config.RANDOM_SEED, n_jobs=-1, oob_score=True,
    )
    model.fit(X.loc[split.train_idx], y_train)

    oob_abs = np.abs(model.oob_prediction_ - y_train.to_numpy())
    n = len(oob_abs)
    q_level = min(1.0, np.ceil((n + 1) * interval_level) / n)
    halfwidth = float(np.quantile(oob_abs, q_level, method="higher"))

    explorer = Explorer(
        df=df, X=X, split=split, agg=agg, model=model,
        interval_halfwidth=halfwidth, interval_level=interval_level,
        holdout_coverage=float("nan"), holdout_pred=np.empty(0),
    )
    test = split.test_idx
    point, low, high = explorer.predict_interval(X.loc[test], seasons.loc[test])
    actual = y_raw.loc[test].to_numpy()
    explorer.holdout_pred = point
    explorer.holdout_coverage = float(np.mean((actual >= low) & (actual <= high)))
    return explorer


def _cache_key() -> str:
    h = hashlib.sha256()
    for path in (TRANSFERS_ZIP, RATINGS_ZIP):
        stat = path.stat()
        h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for src in sorted(Path(__file__).parent.glob("*.py")):
        h.update(src.read_bytes())
    import sklearn

    h.update(sklearn.__version__.encode())
    return h.hexdigest()[:16]


def load_or_build(cache_dir: Path = DEFAULT_CACHE_DIR) -> Explorer:
    """Load the fitted explorer from disk, or fit and cache it."""
    import joblib

    cache_dir = Path(cache_dir)
    path = cache_dir / f"explorer_{_cache_key()}.joblib"
    if path.exists():
        return joblib.load(path)
    explorer = fit_explorer()
    cache_dir.mkdir(parents=True, exist_ok=True)
    for stale in cache_dir.glob("explorer_*.joblib"):
        stale.unlink()
    joblib.dump(explorer, path)
    return explorer
