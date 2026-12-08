"""One dataset build for every consumer: the audit script, the explorer and the tests.

``scripts/run_audit.py`` and ``fta.explorer`` used to carry their own copies of
the load -> join -> split -> aggregate -> feature sequence. They agreed only
because a test compared their outputs. Both now call ``build_dataset``.

Order matters, and each step only sees what it may:

1. load transfers (all seasons, kept as *history*) and the pre-window FIFA
   editions;
2. strict identity join for the in-scope seasons;
3. temporal split;
4. fold-safe season medians (target deflation) fitted on training rows only;
5. as-of market levels for leagues and clubs from strictly earlier seasons of
   the full transfer history;
6. features; missing values filled with training-fold medians.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fta import config
from fta.data import load_fifa, load_transfers
from fta.features import (
    TEN_FACTORS,
    FoldSafeAggregates,
    asof_strength,
    build_ten_factors,
    parse_fifa_stat,
    temporal_split,
)
from fta.leagues import league_country, league_key
from fta.matching import normalize_text, strict_join
from fta.regions import to_region

FACE_STATS = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]

# The extended set, chosen by rolling-origin CV on the training seasons only
# (scripts/select_model.py): the ten factors' football core, plus pre-window
# status (reputation, wage, loan) and market context on both sides of the deal.
# It drops the hand-built xG/xA proxies and Passport_Premium. Adding the
# passport flag back moves CV MAE by 0.3%, inside fold-to-fold noise; a
# nationality flag in a fairness-audited model needs evidence to be in, not
# out. FIFA's six face attributes were tried as well (``extended_face``) and
# made CV error worse.
EXTENDED_FEATURES = [
    "Contract_Duration", "Age_Feature", "Ability_Overall", "Ability_Potential",
    "Position_Feature", "Home_Nation_Transfer", "Financial_Strength",
    "Selling_League_Strength", "Buying_Club_Strength", "Selling_Club_Strength",
    "Intl_Reputation", "Log_Wage", "On_Loan",
]

FEATURE_SETS = {
    "ten": TEN_FACTORS,
    "extended": EXTENDED_FEATURES,
    "extended_face": EXTENDED_FEATURES + [s.capitalize() for s in FACE_STATS],
}

FEATURE_NOTES = {
    "Contract_Duration": "Years left on the contract being bought out (pre-window FIFA edition)",
    "Age_Feature": "Player age at the move (transfer record)",
    "Financial_Strength": "Buying league's prior-3-season median fee vs the market, shrunk",
    "Ability_Overall": "FIFA overall rating, edition before the window",
    "Ability_Potential": "FIFA potential rating, same edition",
    "xG_Proxy": "Finishing + positioning (a proxy, not measured xG)",
    "xA_Proxy": "Vision + crossing (a proxy, not measured xA)",
    "Passport_Premium": "1 if a top-10 footballing nationality",
    "Position_Feature": "0 GK · 1 DEF · 2 MID · 3 FWD",
    "Home_Nation_Transfer": "1 if moving to a league in the player's own country",
    "Selling_League_Strength": "Selling league's prior-3-season median fee vs the market, shrunk",
    "Buying_Club_Strength": "Buying club's prior-3-season median fee paid vs the market, shrunk",
    "Selling_Club_Strength": "Selling club's prior-3-season median fee received vs the market, shrunk",
    "Intl_Reputation": "FIFA international reputation, 1-5, pre-window",
    "Log_Wage": "log(1 + weekly wage in EUR) at the selling club, pre-window",
    "On_Loan": "1 if the player was on loan when the snapshot was taken",
    "Pace": "FIFA face attribute (goalkeepers: training median)",
    "Shooting": "FIFA face attribute",
    "Passing": "FIFA face attribute",
    "Dribbling": "FIFA face attribute",
    "Defending": "FIFA face attribute",
    "Physic": "FIFA face attribute",
}


def prepare_history(transfers: pd.DataFrame) -> pd.DataFrame:
    """Every transfer with a fee, with country-safe league keys and club keys."""
    h = transfers.dropna(subset=["Transfer_fee"]).copy()
    h["Transfer_fee_in_mln"] = h["Transfer_fee"] / 1e6
    h["league_key_to"] = [league_key(lg, c) for lg, c in zip(h["League_to"], h["Team_to"])]
    h["league_key_from"] = [league_key(lg, c) for lg, c in zip(h["League_from"], h["Team_from"])]
    h["league_country_to"] = [league_country(lg, c) for lg, c in zip(h["League_to"], h["Team_to"])]
    h["club_to"] = h["Team_to"].map(normalize_text)
    h["club_from"] = h["Team_from"].map(normalize_text)
    return h


def build_extended(df: pd.DataFrame) -> pd.DataFrame:
    """Columns of ``EXTENDED_FEATURES`` that ``build_ten_factors`` does not make."""
    out = df.copy()
    out["Intl_Reputation"] = pd.to_numeric(out.get("international_reputation"), errors="coerce")
    out["Log_Wage"] = np.log1p(pd.to_numeric(out.get("wage_eur"), errors="coerce"))
    out["On_Loan"] = out.get("loaned_from", pd.Series(index=out.index, dtype=object)).notna().astype(int)
    for stat in FACE_STATS:
        out[stat.capitalize()] = out[stat].map(parse_fifa_stat) if stat in out.columns else np.nan
    return out


@dataclass
class Joined:
    """The transfer history, the in-scope rows, the FIFA editions and their join."""

    history: pd.DataFrame
    scope: pd.DataFrame
    fifa: pd.DataFrame
    matched: pd.DataFrame  # every in-scope row, with ``match_tier`` (incl. "unmatched")


def join_scope(seasons=None, edition_offset: int | None = None) -> Joined:
    """Load and strictly join the in-scope seasons to their pre-window FIFA edition.

    ``edition_offset`` defaults to ``config.FIFA_EDITION_OFFSET``; -1 rebuilds the
    old post-move join, used only as the "without" case in ``fta.impact``.
    """
    offset = config.FIFA_EDITION_OFFSET if edition_offset is None else edition_offset
    seasons = list(seasons or (*config.TRAIN_SEASONS, config.HOLDOUT_SEASON))
    history = prepare_history(load_transfers())
    scope = history[history["Season_transferred"].isin(seasons)]
    scope = scope.dropna(subset=["Name"])
    scope = scope[scope["Age"] > 0].reset_index(drop=True)

    fifa = load_fifa(years=tuple(sorted({s - offset for s in seasons})), edition_offset=offset)
    matched = strict_join(scope, fifa)
    matched["Region"] = matched["Nationality"].map(to_region)
    return Joined(history, scope, fifa, matched)


def build_dataset(feature_set: str = "extended", seasons=None, joined: Joined | None = None):
    """Join, split and engineer features without leaking the holdout season.

    Returns ``(df, X, split, agg)``: the matched transfers with every engineered
    column, the feature matrix for ``feature_set`` (missing values filled with
    training-fold medians), the temporal split and the fitted fold-safe
    aggregates. Pass ``joined`` to reuse an existing ``join_scope`` result.
    """
    features = FEATURE_SETS[feature_set]
    joined = joined or join_scope(seasons)
    history = joined.history
    df = joined.matched[joined.matched["match_tier"] != "unmatched"].reset_index(drop=True)

    split = temporal_split(df["Season_transferred"])
    agg = FoldSafeAggregates().fit(df.loc[split.train_idx], league_col="league_key_to")
    df = agg.transform(df)

    df["buying_league_strength"] = asof_strength(df, history, "league_key_to")
    df["Selling_League_Strength"] = asof_strength(df, history, "league_key_from")
    df["Buying_Club_Strength"] = asof_strength(df, history, "club_to")
    df["Selling_Club_Strength"] = asof_strength(df, history, "club_from")
    df = build_extended(build_ten_factors(df))

    X = df[features].astype(float)
    X = X.fillna(X.loc[split.train_idx].median())
    return df, X, split, agg

