"""Feature engineering, with the leakage paths closed.

Five separate leaks have been found in this pipeline and all are addressed
here or in ``fta.data``:

1. **Target-derived aggregates over the whole dataset.** League strength was a
   rolling mean of fee medians computed across every row, then handed to the
   model as a feature; season mean fee did the same. Each test row's own fee
   contributed to a feature it was then predicted from. ``FoldSafeAggregates``
   fits on the training fold only and maps onto test rows.
2. **FIFA ratings from after the transfer.** A 2016 summer move was matched to
   FIFA 17, released that September, whose overall/potential had already
   absorbed the move. ``fta.data.load_fifa`` now labels each edition with the
   season it legitimately precedes.
3. **Random splits across a time series.** ``temporal_split`` splits by season
   and returns explicitly-named objects so a later cell cannot silently rebind
   the same names to a random split, which is exactly what notebook cell 26 did
   to cell 22's temporal split.
4. **League strength fitted on the whole training fold.** Fixing (1) by fitting
   on training rows still left each training row's own fee inside its league's
   median, and gave 2015 rows a strength computed from 2016-17 fees.
   ``asof_strength`` uses strictly earlier seasons only, for every row.
5. **League labels pooled across countries** ("Super League" = China +
   Switzerland + Greece), which corrupted both league strength and the
   home-nation flag. See ``fta.leagues``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fta.config import HOLDOUT_SEASON, STRENGTH_SHRINKAGE, STRENGTH_WINDOW
from fta.leagues import league_country


def parse_fifa_stat(stat):
    """FIFA sub-ratings ship as ``'94+3'`` / ``'94-1'``; take the base value."""
    if isinstance(stat, str):
        import re

        parts = re.split(r"[+-]", stat.strip())
        try:
            return float(parts[0])
        except (ValueError, IndexError):
            return np.nan
    try:
        return float(stat)
    except (TypeError, ValueError):
        return np.nan


@dataclass
class TemporalSplit:
    """Train/test index sets for a strictly forward-looking evaluation."""

    train_idx: pd.Index
    test_idx: pd.Index
    holdout_season: int

    def __post_init__(self):
        if len(self.test_idx) == 0:
            raise ValueError(f"Temporal split produced an empty {self.holdout_season} test set.")
        overlap = self.train_idx.intersection(self.test_idx)
        if len(overlap):
            raise ValueError("Temporal split leaked: train and test share rows.")


def temporal_split(seasons: pd.Series, holdout_season: int = HOLDOUT_SEASON) -> TemporalSplit:
    """Train on every season strictly before ``holdout_season``, test on it.

    Returns a ``TemporalSplit`` object rather than a bare four-tuple. The names
    ``X_train``/``X_test`` were, in the notebook, produced once by a temporal
    split (cell 22) and then rebound by a random 70/30 split (cell 26), so
    every downstream claim of "out-of-sample" depended on execution order. A
    distinct type makes that substitution impossible to do by accident.
    """
    seasons = pd.Series(seasons)
    return TemporalSplit(
        train_idx=seasons.index[seasons < holdout_season],
        test_idx=seasons.index[seasons == holdout_season],
        holdout_season=holdout_season,
    )


class FoldSafeAggregates:
    """Target-derived group aggregates fitted on training rows only.

    ``fit`` sees training rows; ``transform`` maps the fitted statistics onto
    any rows. Unseen categories fall back to the global training statistic, so
    a 2018-only league gets the training-set average rather than a value
    derived from its own held-out fees.
    """

    def __init__(self, target: str = "Transfer_fee_in_mln"):
        self.target = target
        self.league_median_ = None
        self.season_mean_ = None
        self.season_median_ = None
        self.global_median_ = None
        self.global_mean_ = None

    def fit(self, train_df: pd.DataFrame, league_col: str = "League_to", season_col: str = "Season_transferred"):
        y = train_df[self.target]
        self.global_median_ = float(y.median())
        self.global_mean_ = float(y.mean())
        self.league_median_ = train_df.groupby(league_col)[self.target].median()
        self.season_mean_ = train_df.groupby(season_col)[self.target].mean()
        self.season_median_ = train_df.groupby(season_col)[self.target].median()
        # League strength is no longer fitted here: a fold-level statistic puts
        # each training row's own fee inside its feature. See ``asof_strength``.
        self._league_col = league_col
        self._season_col = season_col
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.league_median_ is None:
            raise RuntimeError("FoldSafeAggregates.transform called before fit.")
        out = df.copy()
        out["league_median_fee_to"] = out[self._league_col].map(self.league_median_).fillna(self.global_median_)
        out["season_mean_fee"] = out[self._season_col].map(self.season_mean_).fillna(self.global_mean_)
        out["season_median_fee"] = out[self._season_col].map(self.season_median_).fillna(self.global_median_)
        return out

    def deflate(self, fees: pd.Series, seasons: pd.Series) -> pd.Series:
        """Express fees in units of that season's training-fold median fee.

        Between 2014 and 2018 the median top-250 fee ran roughly 7 -> 10 -> 12
        -> 13 -> 9 M EUR. Season was never a feature, so that market drift had
        nowhere to go but into the player attributes: a 2017 winger looks
        "worth more" than an identical 2014 winger and the model attributes the
        difference to the player. Modelling the deflated target removes the
        drift instead of laundering it.
        """
        scale = pd.Series(seasons).map(self.season_median_).fillna(self.global_median_)
        return pd.Series(np.asarray(fees, dtype=float) / scale.values, index=pd.Series(fees).index)

    def reflate(self, deflated, seasons: pd.Series) -> pd.Series:
        scale = pd.Series(seasons).map(self.season_median_).fillna(self.global_median_)
        return pd.Series(np.asarray(deflated, dtype=float) * scale.values, index=scale.index)


def asof_strength(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    key: str,
    season_col: str = "Season_transferred",
    target: str = "Transfer_fee_in_mln",
    window: int = STRENGTH_WINDOW,
    shrinkage: float = STRENGTH_SHRINKAGE,
) -> pd.Series:
    """Market level of ``rows[key]`` (a league or club) as known before each row's season.

    For a row in season S, take every fee in ``history`` with the same ``key``
    from seasons S-window .. S-1 and compare its median with the median of all
    fees in those seasons. The ratio is shrunk toward 1 (the market) by
    ``n / (n + shrinkage)``, so a league seen twice cannot claim to be twice
    as rich. A key with no prior fees is exactly 1.

    Only strictly earlier seasons are used, for training and holdout rows
    alike: no row's own fee, and no future fee, can reach its feature. The
    ratio is unitless, so it does not carry fee inflation into the inputs of a
    model trained on season-deflated fees.
    """
    hist = history[[key, season_col, target]].dropna()
    out = pd.Series(1.0, index=rows.index, dtype=float)
    for season in pd.unique(rows[season_col]):
        past = hist[(hist[season_col] < season) & (hist[season_col] >= season - window)]
        if past.empty:
            continue
        market = float(past[target].median())
        stats = past.groupby(key)[target].agg(["median", "size"])
        ratio = stats["median"] / market
        weight = stats["size"] / (stats["size"] + shrinkage)
        level = 1.0 + weight * (ratio - 1.0)
        mask = rows[season_col] == season
        out.loc[mask] = rows.loc[mask, key].map(level).fillna(1.0).to_numpy()
    return out


TOP_NATIONS = [
    "Brazil", "Argentina", "France", "Germany", "Spain",
    "England", "Italy", "Portugal", "Netherlands", "Belgium",
]



def group_position(pos) -> int:
    """0 GK / 1 DEF / 2 MID / 3 FWD from a FIFA position string."""
    if not isinstance(pos, str):
        return 0
    first = pos.split(",")[0].strip()
    if first in {"ST", "CF", "LW", "RW", "LS", "RS", "RF", "LF"}:
        return 3
    if first in {"CAM", "CM", "CDM", "LM", "RM", "LAM", "RAM", "LDM", "RDM"}:
        return 2
    if first in {"CB", "LB", "RB", "LWB", "RWB", "LCB", "RCB"}:
        return 1
    return 0


TEN_FACTORS = [
    "Contract_Duration",
    "Age_Feature",
    "Financial_Strength",
    "Ability_Overall",
    "Ability_Potential",
    "xG_Proxy",
    "xA_Proxy",
    "Passport_Premium",
    "Position_Feature",
    "Home_Nation_Transfer",
]


def build_ten_factors(merged: pd.DataFrame, season_col: str = "Season_transferred") -> pd.DataFrame:
    """Materialise the ten audit factors on a joined transfer/FIFA frame.

    ``Financial_Strength`` must already have been supplied by a fitted
    ``FoldSafeAggregates`` (as ``buying_league_strength``) - this function
    refuses to compute it, because computing it here is what made it leak.
    """
    if "buying_league_strength" not in merged.columns:
        raise ValueError(
            "buying_league_strength missing: compute it with asof_strength from "
            "strictly earlier seasons before building features, so the league "
            "aggregate is never derived from the row's own or a later fee."
        )

    out = merged.copy()
    contract_end = pd.to_numeric(out.get("contract_valid_until"), errors="coerce")
    out["Contract_Duration"] = (contract_end - out[season_col]).clip(lower=0).fillna(2.0)
    # Age at the move, from the transfer record. FIFA's ``age`` is as of the
    # snapshot, which is now (correctly) up to a year before the move.
    age_col = "Age" if "Age" in out.columns else "age"
    out["Age_Feature"] = pd.to_numeric(out[age_col], errors="coerce")
    out["Financial_Strength"] = out["buying_league_strength"]
    out["Ability_Overall"] = pd.to_numeric(out["overall"], errors="coerce")
    out["Ability_Potential"] = pd.to_numeric(out["potential"], errors="coerce")
    out["xG_Proxy"] = out["attacking_finishing"].map(parse_fifa_stat) + out["mentality_positioning"].map(parse_fifa_stat)
    out["xA_Proxy"] = out["mentality_vision"].map(parse_fifa_stat) + out["attacking_crossing"].map(parse_fifa_stat)
    out["Passport_Premium"] = out["Nationality"].isin(TOP_NATIONS).astype(int)
    out["Position_Feature"] = out["player_positions"].map(group_position)
    if "league_country_to" in out.columns:
        dest_country = out["league_country_to"]
    else:
        clubs = out["Team_to"] if "Team_to" in out.columns else pd.Series(None, index=out.index)
        dest_country = pd.Series([league_country(lg, c) for lg, c in zip(out["League_to"], clubs)], index=out.index)
    out["Home_Nation_Transfer"] = (out["Nationality"] == dest_country).astype(int)
    return out
