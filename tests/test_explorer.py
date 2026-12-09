"""The UI's model layer must reproduce the audit, not a variant of it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fta.explorer import Explorer, fit_explorer
from fta.features import TEN_FACTORS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _row(**overrides):
    base = {f: 1.0 for f in TEN_FACTORS}
    base.update({"League_to": "Premier League"})
    base.update(overrides)
    return pd.Series(base)


def test_nationality_counterfactual_only_touches_nationality_features():
    row = _row(Passport_Premium=0.0, Home_Nation_Transfer=0.0, Ability_Overall=82.0)
    cf = Explorer.nationality_features(row, "England", TEN_FACTORS)
    assert cf["Passport_Premium"] == 1.0
    assert cf["Home_Nation_Transfer"] == 1.0  # Premier League -> England
    unchanged = [f for f in TEN_FACTORS if f not in {"Passport_Premium", "Home_Nation_Transfer"}]
    assert (cf[unchanged] == row[unchanged].astype(float)).all()


def test_nationality_counterfactual_outside_top_nations():
    row = _row(Passport_Premium=1.0, Home_Nation_Transfer=1.0)
    cf = Explorer.nationality_features(row, "Ghana", TEN_FACTORS)
    assert cf["Passport_Premium"] == 0.0
    assert cf["Home_Nation_Transfer"] == 0.0


def test_home_nation_counterfactual_reads_the_clubs_country_not_the_label():
    # "Super League" is China, Switzerland or Greece depending on the club.
    row = _row(Home_Nation_Transfer=0.0, League_to="Super League", Team_to="FC Basel")
    assert Explorer.nationality_features(row, "Switzerland", TEN_FACTORS)["Home_Nation_Transfer"] == 1.0
    assert Explorer.nationality_features(row, "China PR", TEN_FACTORS)["Home_Nation_Transfer"] == 0.0


def test_counterfactual_without_passport_feature():
    features = [f for f in TEN_FACTORS if f != "Passport_Premium"]
    cf = Explorer.nationality_features(_row(), "England", features)
    assert "Passport_Premium" not in cf.index


@pytest.fixture(scope="module")
def explorer():
    return fit_explorer()


def test_explorer_matches_committed_scorecard(explorer):
    card = json.loads((REPO_ROOT / "results" / "scorecard.json").read_text(encoding="utf-8"))
    committed = next(m for m in card["models"] if m["model"] == "rf_season_deflated")
    y = explorer.df.loc[explorer.split.test_idx, "Transfer_fee_in_mln"].to_numpy()
    mae = float(np.mean(np.abs(explorer.holdout_pred - y)))
    assert mae == pytest.approx(committed["mae"], rel=1e-9)


def test_intervals_bracket_the_point_and_never_go_negative(explorer):
    idx = explorer.split.test_idx
    point, low, high = explorer.predict_interval(explorer.X.loc[idx], explorer.df.loc[idx, "Season_transferred"])
    assert (low >= 0).all()
    assert (low <= point).all() and (point <= high).all()
    assert 0.0 <= explorer.holdout_coverage <= 1.0


def test_shap_contributions_are_additive_in_euros(explorer):
    idx = explorer.split.test_idx[:5]
    seasons = explorer.df.loc[idx, "Season_transferred"]
    contribs, base = explorer.shap_contributions(explorer.X.loc[idx], seasons)
    # Interventional SHAP is additive up to float error over the background
    # rows: within 1,000 EUR on fees of tens of millions.
    np.testing.assert_allclose(contribs.sum(axis=1).to_numpy() + base,
                               explorer.predict(explorer.X.loc[idx], seasons), atol=1e-3)


def test_proxy_counterfactual_moves_status_inputs_to_the_target_region(explorer):
    idx = explorer.split.test_idx[0]
    row = explorer.df.loc[idx]
    target = "Ghana" if row["Region"] != "Africa" else "France"
    _, notes = explorer.proxy_counterfactual(row, target, explorer.features)
    assert notes["target_region"] != notes["source_region"]
    assert set(notes["mapped"]) == {"Log_Wage", "Intl_Reputation"}
    same, same_notes = explorer.proxy_counterfactual(row, row["Nationality"], explorer.features)
    assert same_notes["mapped"] == {}


def test_lime_explanation_reports_seed_spread(explorer):
    idx = explorer.split.test_idx[0]
    out = explorer.lime_explanation(explorer.X.loc[[idx]], explorer.df.loc[idx, "Season_transferred"],
                                    seeds=(0, 1), num_samples=500)
    assert set(out.columns) >= {"weight", "weight_sd", "top_k_share"}
    assert (out["weight_sd"] >= 0).all()
