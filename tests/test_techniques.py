"""Known-answer tests for the rebuilt notebook techniques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fta.techniques import (
    fee_bands,
    inverse_frequency_weights,
    paradox_grid,
    residual_balancer,
    reweighting_summary,
    stratified_split_diagnostic,
)


def test_inverse_frequency_weights_equalise_region_mass():
    regions = np.array(["A"] * 80 + ["B"] * 20)
    y = np.tile(np.arange(1, 11, dtype=float), 10)
    w = inverse_frequency_weights(regions, y, min_group=10)
    assert w.mean() == pytest.approx(1.0)
    mass = pd.Series(w.to_numpy()).groupby(regions).sum()
    assert mass["A"] == pytest.approx(mass["B"], rel=0.05)
    # The minority row carries ~4x the weight of a majority row.
    assert w[regions == "B"].mean() / w[regions == "A"].mean() == pytest.approx(4.0, rel=0.05)


def test_reweighting_summary_reports_effective_n():
    regions = np.array(["A"] * 9 + ["B"])
    w = np.array([1.0] * 9 + [9.0])
    out = reweighting_summary(regions, w, regions)
    assert out["weighted_share"]["A"] == pytest.approx(0.5)
    assert out["effective_n"] == pytest.approx(18 ** 2 / (9 + 81))


def test_fee_bands_are_quantiles():
    bands = fee_bands(np.arange(100, dtype=float))
    assert sorted(bands.unique()) == [0, 1, 2, 3, 4]
    assert (bands.value_counts() == 20).all()


def test_paradox_grid_flags_sign_reversal():
    # Group G is negative overall, driven by one stratum, while the majority
    # of its strata are positive: the overall sign misdescribes most of G.
    df = pd.DataFrame({
        "g": ["G"] * 15 + ["H"] * 15,
        "s": (["s1"] * 5 + ["s2"] * 5 + ["s3"] * 5) * 2,
        "residual": [-10.0] * 5 + [1.0] * 10 + [2.0] * 15,
    })
    out = paradox_grid(df, "g", "s", min_global=10, min_within=5).set_index("group_value")
    assert out.loc["G", "global_mean_residual"] < 0
    assert out.loc["G", "possible_paradox"]
    assert not out.loc["H", "possible_paradox"]


def test_residual_balancer_removes_training_offset():
    regions = np.array(["A"] * 5 + ["B"] * 5)
    y = np.array([10.0] * 5 + [20.0] * 5)
    oob = np.array([8.0] * 5 + [23.0] * 5)  # A under-predicted by 2, B over by 3
    shifted, corr = residual_balancer(oob, y, regions, np.array([8.0, 23.0]), np.array(["A", "B"]), shrinkage=0)
    assert corr["A"] == pytest.approx(2.0)
    assert corr["B"] == pytest.approx(-3.0)
    assert shifted.tolist() == pytest.approx([10.0, 20.0])


def test_stratified_split_mixes_holdout_season_into_training():
    rng = np.random.default_rng(0)
    n = 400
    seasons = pd.Series(rng.choice([2015, 2016, 2017, 2018], size=n))
    regions = pd.Series(rng.choice(["A", "B", "C"], size=n))
    y = pd.Series(rng.lognormal(2, 1, size=n))
    out = stratified_split_diagnostic(regions, y, seasons)
    assert out["temporal"]["holdout_rows_in_train"] == 0
    assert out["stratified"]["holdout_rows_in_train"] > 0
    assert set(out["temporal"]["test_seasons"]) == {2018}


def test_point_estimate_verdict_counts_small_groups_the_audit_rule_ignores():
    from fta.impact import point_estimate_verdict

    # A 6-row group off by 3 M€: reportable, so the point-estimate rule fails
    # the model on it, while the audit rule (n >= 30) would not count it.
    y = np.zeros(66)
    pred = np.concatenate([np.zeros(60), np.full(6, 3.0)])
    regions = np.array(["A"] * 60 + ["B"] * 6)
    out = point_estimate_verdict(y, pred, regions)
    assert out["status"] == "FAIL"
    assert out["worst_group"] == "B"
    assert out["groups_counted"] == 2


def test_stratified_indices_partition_rows():
    from fta.techniques import stratified_indices

    rng = np.random.default_rng(1)
    regions = rng.choice(["A", "B"], size=200)
    tr, te = stratified_indices(regions, rng.lognormal(2, 1, size=200))
    assert len(tr) + len(te) == 200
    assert not set(tr) & set(te)


def test_residual_balancer_shrinks_thin_regions_toward_zero():
    regions = np.array(["A"] * 5)
    y = np.full(5, 10.0)
    _, corr = residual_balancer(np.full(5, 8.0), y, regions, np.array([8.0]), np.array(["A"]), shrinkage=5)
    assert corr["A"] == pytest.approx(1.0)  # 2.0 * 5 / (5 + 5)


def test_inverse_frequency_weights_pool_tiny_regions_and_respect_the_cap():
    regions = np.array(["A"] * 300 + ["B"] * 100 + ["C"])  # C is a single row
    y = np.tile(np.arange(1, 6, dtype=float), 81)[:401]
    w = inverse_frequency_weights(regions, y, min_group=30, cap=5.0)
    assert w.max() <= 5.0 + 1e-9
    assert w.mean() == pytest.approx(1.0)
    # The lone C row is pooled, not handed the mass of a whole region.
    assert w.iloc[-1] < 5.0 + 1e-9


def test_league_error_weights_use_only_earlier_seasons_and_shrink():
    from fta.techniques import league_error_weights

    rng = np.random.default_rng(0)
    n = 300
    seasons = np.repeat([2015, 2016, 2017], 100)
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + rng.normal(0, 0.1, n)
    leagues = np.where(np.arange(n) % 2 == 0, "easy", "hard")
    y[leagues == "hard"] += rng.normal(0, 3, (leagues == "hard").sum())
    w = league_error_weights(X, y, leagues, seasons)
    assert w.mean() == pytest.approx(1.0)
    assert w[leagues == "hard"].mean() > w[leagues == "easy"].mean()


def test_paradox_grid_does_not_support_a_reversal_built_on_noise():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"g": ["G"] * 60, "s": ["s1", "s2", "s3"] * 20,
                       "residual": rng.normal(0, 10, 60)})
    out = paradox_grid(df, "g", "s", min_global=10, min_within=5)
    assert not out["supported_reversal"].any()


def test_linear_recalibration_recovers_a_compressed_slope():
    from fta.techniques import linear_recalibration

    y = np.linspace(1, 10, 200)
    oob = 5.5 + 0.5 * (y - 5.5)  # predictions squeezed toward the middle
    a, b = linear_recalibration(oob, y)
    assert b == pytest.approx(2.0)
    assert a + b * 5.5 == pytest.approx(5.5)


def test_ale_recovers_a_linear_effect_and_ignores_a_dead_feature():
    from sklearn.linear_model import LinearRegression

    from fta.techniques import ale_curve

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(0, 10, 500), "b": rng.uniform(0, 10, 500)})
    model = LinearRegression().fit(X, 3 * X["a"])
    grid, ale, _ = ale_curve(model, X, "a")
    assert (ale[-1] - ale[0]) == pytest.approx(3 * (grid[-1] - grid[0]), rel=1e-6)
    _, ale_b, _ = ale_curve(model, X, "b")
    assert max(abs(v) for v in ale_b) < 1e-6


def test_proxy_gap_and_paired_interval():
    from fta.proxy import max_gap, paired_gap_diff_ci

    regions = np.array(["A"] * 50 + ["B"] * 50)
    a = np.concatenate([np.full(50, -2.0), np.zeros(50)]) + np.random.default_rng(1).normal(0, 0.1, 100)
    assert max_gap(a, regions, ["A", "B"]) == pytest.approx(2.0, abs=0.1)
    lo, hi = paired_gap_diff_ci(a, a * 0.0, regions, ["A", "B"], n_samples=200)
    assert lo > 1.5 and hi < 2.5
