"""Model layer for the interactive audit explorer (``app/``).

The UI must not invent its own pipeline, so everything here reuses the same
join, temporal split, fold-safe aggregates and season-deflated Random Forest as
``scripts/run_audit.py`` (model ``rf_season_deflated``). On top of that it adds
the three things an interactive view needs and the batch scripts do not:

* a **prediction interval** for every fee, so the UI never shows a bare point
  estimate. It is a split-conformal interval built from the forest's
  out-of-bag predictions on the training seasons, with a width proportional
  to the predicted fee (``fta.conformal``); its empirical coverage on the
  held-out season is reported next to it rather than assumed;
* per-row **SHAP** contributions converted back to millions of euros;
* **counterfactuals** that change only a player's nationality and recompute
  the features that depend on it.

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
from fta.conformal import conformal_quantile, relative_interval, relative_scores
from fta.data import RATINGS_ZIP, REPO_ROOT, TRANSFERS_ZIP
from fta.features import TOP_NATIONS, FoldSafeAggregates, TemporalSplit
from fta.leagues import league_country
from fta.pipeline import FEATURE_SETS, build_dataset

DEFAULT_CACHE_DIR = REPO_ROOT / ".cache"
INTERVAL_LEVEL = 0.80
# Inputs that carry region signal (the proxy test points at them); moved by
# quantile mapping in ``proxy_counterfactual``.
PROXY_FEATURES = ("Log_Wage", "Intl_Reputation")
CATEGORICAL_FEATURES = ("Position_Feature", "On_Loan", "Home_Nation_Transfer", "Passport_Premium")
LIME_SEEDS = (0, 1, 2, 3, 4)
PRIMARY_FEATURE_SET = "extended"
# Chosen on rolling-origin CV inside the training seasons (scripts/select_model.py).
RF_PARAMS = dict(n_estimators=300, max_features="sqrt", min_samples_leaf=2)


def make_forest(**extra) -> RandomForestRegressor:
    """The primary model; run_audit.py and the explorer build it from here."""
    return RandomForestRegressor(**RF_PARAMS, random_state=config.RANDOM_SEED, n_jobs=-1, **extra)


@dataclass
class Explorer:
    """Everything the UI needs, fitted once."""

    df: pd.DataFrame
    X: pd.DataFrame
    split: TemporalSplit
    agg: FoldSafeAggregates
    model: RandomForestRegressor
    features: list
    interval_radius: float  # relative: the interval is pred * [1 - r, 1 + r] (fta.conformal)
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
        return self.model.predict(X_rows[self.features]) * self.season_scale(seasons)

    def predict_interval(self, X_rows: pd.DataFrame, seasons):
        """``(point, low, high)`` in millions of euros. Fees cannot go below zero."""
        deflated = self.model.predict(X_rows[self.features])
        scale = self.season_scale(seasons)
        low, high = relative_interval(deflated, self.interval_radius, scale)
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

            # Interventional SHAP against training rows: credit among correlated
            # inputs is not split by the trees' split order (path-dependent).
            background = self.X.loc[self.split.train_idx, self.features].sample(
                min(100, len(self.split.train_idx)), random_state=config.RANDOM_SEED)
            cached = shap.TreeExplainer(self.model, data=background, feature_perturbation="interventional")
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
        values = np.asarray(explainer.shap_values(X_rows[self.features], check_additivity=False))
        scale = self.season_scale(seasons)
        base = float(np.ravel(explainer.expected_value)[0])
        contribs = pd.DataFrame(values * scale[:, None], columns=self.features, index=X_rows.index)
        return contribs, base * scale

    # ---------------------------------------------------- counterfactuals
    @staticmethod
    def nationality_features(row: pd.Series, nationality: str, features) -> pd.Series:
        """The model inputs for ``row`` as if the player held ``nationality``.

        Only ``Home_Nation_Transfer`` (and ``Passport_Premium``, when the feature
        set has it) are functions of nationality; every ability, age, contract
        and league input is held fixed. Nationality can still reach the model indirectly (through
        the buying league, for example) - that channel is what the proxy-leakage
        test measures, and a counterfactual on explicit features cannot see it.
        """
        out = row[list(features)].astype(float).copy()
        if "Passport_Premium" in out.index:
            out["Passport_Premium"] = float(nationality in TOP_NATIONS)
        if "Home_Nation_Transfer" in out.index:
            country = row.get("league_country_to")
            if not isinstance(country, str):
                country = league_country(row.get("League_to"), row.get("Team_to"))
            out["Home_Nation_Transfer"] = float(country == nationality)
        return out

    def proxy_counterfactual(self, row: pd.Series, nationality: str, features) -> tuple[pd.Series, dict]:
        """Explicit flags as in ``nationality_features``, plus status proxies re-mapped by region.

        Nationality does not only switch a flag: in this market a player's
        wage and FIFA reputation differ by origin region. This counterfactual
        moves each ``PROXY_FEATURES`` value to the *same percentile* of the
        target region's training distribution (quantile mapping), so a player
        at his own region's 70th wage percentile gets the target region's
        70th. It is a path-specific counterfactual under a stated assumption
        (proxies follow region at a fixed within-region rank), not a causal
        estimate. Regions with fewer than ``MIN_SUPPORT`` training rows are
        not mapped, and the returned notes say so.
        """
        from fta.regions import to_region

        out = self.nationality_features(row, nationality, features)
        source, target = row.get("Region"), to_region(nationality)
        train = self.df.loc[self.split.train_idx]
        notes = {"source_region": source, "target_region": target, "mapped": {}, "skipped": None}
        if source == target:
            notes["skipped"] = "same region: no proxy shift"
            return out, notes
        sizes = train["Region"].value_counts()
        if sizes.get(source, 0) < config.MIN_SUPPORT or sizes.get(target, 0) < config.MIN_SUPPORT:
            notes["skipped"] = (f"fewer than {config.MIN_SUPPORT} training transfers in "
                                f"{source if sizes.get(source, 0) < config.MIN_SUPPORT else target}")
            return out, notes
        X_train = self.X.loc[self.split.train_idx]
        for f in PROXY_FEATURES:
            if f not in out.index:
                continue
            src = X_train.loc[(train["Region"] == source).to_numpy(), f].to_numpy()
            tgt = X_train.loc[(train["Region"] == target).to_numpy(), f].to_numpy()
            pct = float((src < out[f]).mean() + 0.5 * (src == out[f]).mean())
            new = float(np.quantile(tgt, min(max(pct, 0.0), 1.0)))
            notes["mapped"][f] = {"from": float(out[f]), "to": new, "percentile": pct}
            out[f] = new
        return out, notes

    def lime_explanation(self, X_row: pd.DataFrame, season, seeds=LIME_SEEDS, num_samples: int = 2000,
                         top_k: int = 5) -> pd.DataFrame:
        """LIME weights in M EUR, averaged over several seeds, with their spread.

        LIME samples perturbations at random, so one seed can rank features
        differently from the next; a single fixed seed hides that. Binary and
        ordinal inputs are declared categorical so they are not cut into
        quartiles. Returns one row per feature: mean weight, standard deviation
        across seeds, and the share of seeds in which it made the top ``top_k``.
        """
        from lime.lime_tabular import LimeTabularExplainer

        X_train = self.X.loc[self.split.train_idx, self.features]
        cats = [i for i, f in enumerate(self.features) if f in CATEGORICAL_FEATURES]
        row = X_row[self.features].to_numpy(dtype=float)[0]
        scale = float(self.season_scale([season])[0])

        def predict(a):
            return self.model.predict(pd.DataFrame(a, columns=self.features))

        weights, labels, tops = [], {}, []
        for seed in seeds:
            explainer = LimeTabularExplainer(X_train.values, feature_names=self.features, mode="regression",
                                             categorical_features=cats, random_state=seed)
            exp = explainer.explain_instance(row, predict, num_features=len(self.features), num_samples=num_samples)
            # as_list() carries the signed weight of each rule as LIME reports it;
            # as_map() lists the same rules in the same order but, for discretised
            # features, with the opposite sign. Take indices from one, weights
            # from the other.
            order = [i for i, _ in exp.as_map()[next(iter(exp.as_map()))]]
            w = {}
            for (rule, weight), i in zip(exp.as_list(), order):
                labels.setdefault(i, rule)
                w[i] = weight
            weights.append([w.get(i, 0.0) * scale for i in range(len(self.features))])
            tops.append(set(sorted(w, key=lambda i: -abs(w[i]))[:top_k]))
        weights = np.asarray(weights)
        return pd.DataFrame({
            "feature": self.features,
            "rule": [labels.get(i, f) for i, f in enumerate(self.features)],
            "weight": weights.mean(axis=0),
            "weight_sd": weights.std(axis=0),
            "top_k_share": [float(np.mean([i in t for t in tops])) for i in range(len(self.features))],
        })

    def nationality_flags(self) -> list:
        return [f for f in ("Passport_Premium", "Home_Nation_Transfer") if f in self.features]

    def flag_flip_effect(self, flag: str = "Home_Nation_Transfer") -> pd.DataFrame:
        """For each held-out transfer: predicted fee with a 0/1 nationality flag on vs off."""
        if flag not in self.features:
            raise KeyError(f"{flag} is not an input of this model")
        idx = self.split.test_idx
        X_on = self.X.loc[idx].copy()
        X_off = self.X.loc[idx].copy()
        X_on[flag] = 1.0
        X_off[flag] = 0.0
        seasons = self.df.loc[idx, "Season_transferred"]
        out = self.df.loc[idx, ["Name", "Nationality", "Region", flag]].copy()
        out["fee_with_flag"] = self.predict(X_on, seasons)
        out["fee_without_flag"] = self.predict(X_off, seasons)
        out["flag_effect"] = out["fee_with_flag"] - out["fee_without_flag"]
        return out


def fit_explorer(interval_level: float = INTERVAL_LEVEL, feature_set: str = PRIMARY_FEATURE_SET) -> Explorer:
    df, X, split, agg = build_dataset(feature_set)
    y_raw = df["Transfer_fee_in_mln"].astype(float)
    seasons = df["Season_transferred"]

    y_train = agg.deflate(y_raw.loc[split.train_idx], seasons.loc[split.train_idx])
    # Same hyperparameters and seed as run_audit.py's rf_season_deflated.
    # oob_score only adds the out-of-bag predictions; it does not change the
    # fitted trees or their predictions.
    model = make_forest(oob_score=True)
    model.fit(X.loc[split.train_idx], y_train)

    radius = conformal_quantile(relative_scores(y_train.to_numpy(), model.oob_prediction_), interval_level)

    explorer = Explorer(
        df=df, X=X, split=split, agg=agg, model=model, features=list(FEATURE_SETS[feature_set]),
        interval_radius=radius, interval_level=interval_level,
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
