#!/usr/bin/env python
"""Run the fairness audit end to end and write every published number to disk.

This script is the answer to the two most serious audit findings: the final
scorecard and the README's headline regional figure were both **hardcoded
literals** transcribed by hand, not computed. Everything either of them
claimed now comes out of this file, into ``results/``, and from there into
``viz.py`` and the README. If the pipeline changes, the published numbers
change with it or CI fails.

    python scripts/run_audit.py

Outputs (all JSON/CSV, all regenerated from scratch):

    results/region_stats.json    - per-region residuals with bootstrap CIs
    results/scorecard.json       - the computed audit verdict
    results/attrition.csv        - join match rate by league / region / season
    results/ambiguity.csv        - surname-collision rate by region
    results/proxy_leakage.csv    - permutation test for proxy features
    results/techniques.json      - the notebook's fairness techniques, rebuilt
                                   on this pipeline (fta.techniques)
    results/run_metadata.json    - inputs, seeds, package versions
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fta import config  # noqa: E402
from fta.explorer import PRIMARY_FEATURE_SET, make_forest  # noqa: E402
from fta.fairness import (  # noqa: E402
    build_scorecard,
    group_residual_table,
)
from fta.impact import run_impact  # noqa: E402
from fta.matching import ambiguity_rate_by, attrition_table  # noqa: E402
from fta.pipeline import build_dataset, join_scope  # noqa: E402
from fta.proxy import proxy_leakage  # noqa: E402
from fta.techniques import run_all as run_techniques  # noqa: E402

RESULTS = REPO_ROOT / "results"


def _clean(obj):
    """Recursively make a payload strict-JSON safe.

    NaN must become ``null``, not the literal ``NaN`` that Python's json module
    emits by default - bare NaN is not valid JSON and every consumer outside
    Python chokes on it. An undefined confidence interval on an n=1 group is
    exactly the case that produces one.
    """
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if np.isnan(value) or np.isinf(value) else value
    if isinstance(obj, (np.str_,)):
        return str(obj)
    return obj


def _dump(path: Path, payload) -> None:
    path.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8")


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    print("Loading data...")
    # Each season is joined to the FIFA edition released *before* its window
    # (fta.data.load_fifa), so no rating, club or contract post-dates the move.
    joined = join_scope()
    transfers, fifa, matched = joined.scope, joined.fifa, joined.matched
    seasons = list(config.TRAIN_SEASONS) + [config.HOLDOUT_SEASON]
    print(f"  transfers in scope ({min(seasons)}-{max(seasons)}): {len(transfers)}")
    print(f"  FIFA player-season rows: {len(fifa)}")

    # ---------------------------------------------------------------- joins
    print("\nJoined transfers to FIFA player-seasons (strict, identity-evidenced):")
    n_matched = int((matched["match_tier"] != "unmatched").sum())
    print(f"  matched {n_matched}/{len(matched)} ({n_matched / len(matched):.1%})")
    print("  by tier:")
    for tier, count in matched["match_tier"].value_counts().items():
        print(f"    {tier:16s} {count:5d}")

    # Attrition accounting - the ~5-in-6 rows that vanish are not a random
    # sample, so the rate is reported by every axis the audit disaggregates on.
    attrition_frames = []
    for axis in ("League_from", "League_to", "Season_transferred"):
        tbl = attrition_table(matched, by=axis)
        tbl.insert(0, "axis", axis)
        tbl = tbl.rename(columns={axis: "value"})
        attrition_frames.append(tbl)
    attrition = pd.concat(attrition_frames, ignore_index=True)
    attrition.to_csv(RESULTS / "attrition.csv", index=False)

    # Surname-collision rate by region: quantifies the join bias rather than
    # asserting it. Region here comes from the matched rows only, so it is a
    # lower bound on the true rate.
    region_lookup = matched.set_index(matched.index)["Region"]
    amb_input = transfers.copy()
    amb_input["Region"] = region_lookup.reindex(amb_input.index).fillna("Unmapped")
    ambiguity = ambiguity_rate_by(amb_input, fifa, by="Region")
    ambiguity.to_csv(RESULTS / "ambiguity.csv", index=False)
    print("\nSurname-collision (ambiguous-match) rate by region:")
    print(ambiguity.to_string(index=False))

    # ------------------------------------ split, aggregates, features
    print(f"\nTemporal split: train {config.TRAIN_SEASONS} / test {config.HOLDOUT_SEASON}")
    featured, X, split, agg = build_dataset(PRIMARY_FEATURE_SET, joined=joined)
    print(f"  train {len(split.train_idx)} rows | test {len(split.test_idx)} rows")
    print(f"  features ({PRIMARY_FEATURE_SET}): {', '.join(X.columns)}")
    # The original ten factors, with the same leak fixes, kept as a comparison.
    _, X_ten, _, _ = build_dataset("ten", joined=joined)
    y_raw = featured["Transfer_fee_in_mln"].astype(float)
    seasons_col = featured["Season_transferred"]

    X_train, X_test = X.loc[split.train_idx], X.loc[split.test_idx]
    y_train_raw, y_test_raw = y_raw.loc[split.train_idx], y_raw.loc[split.test_idx]
    regions_test = featured.loc[split.test_idx, "Region"].to_numpy()

    # ------------------------------------------------ models: raw vs deflated
    # Deflation is the default, not an experimental appendix: the median fee
    # runs 7 -> 10 -> 13 -> 9 M across these seasons and season is not a
    # feature, so without it the drift is absorbed into player attributes.
    print("\nTraining models...")
    results = {}

    rf_raw = make_forest()
    rf_raw.fit(X_train, y_train_raw)
    pred_raw = rf_raw.predict(X_test)
    results["rf_raw_fee"] = pred_raw

    y_train_def = agg.deflate(y_train_raw, seasons_col.loc[split.train_idx])
    rf_def = make_forest()
    rf_def.fit(X_train, y_train_def)
    pred_def = agg.reflate(rf_def.predict(X_test), seasons_col.loc[split.test_idx]).to_numpy()
    results["rf_season_deflated"] = pred_def

    rf_ten = make_forest()
    rf_ten.fit(X_ten.loc[split.train_idx], y_train_def)
    results["rf_ten_factors_deflated"] = agg.reflate(
        rf_ten.predict(X_ten.loc[split.test_idx]), seasons_col.loc[split.test_idx]
    ).to_numpy()

    # ------------------------------------------------------------ scorecards
    scorecards = [
        build_scorecard(name, y_test_raw.to_numpy(), preds, regions_test)
        for name, preds in results.items()
    ]
    scorecard_df = pd.DataFrame([s.as_dict() for s in scorecards])
    print("\n=== FINAL AUDIT SCORECARD (computed) ===")
    print(scorecard_df.to_string(index=False))

    primary_name = "rf_season_deflated"
    primary_pred = results[primary_name]
    primary_card = next(s for s in scorecards if s.model == primary_name)

    # ------------------------------------------------------- region stats
    region_table = group_residual_table(y_test_raw.to_numpy(), primary_pred, regions_test)
    print("\nPer-region residuals on the held-out season, with 95% bootstrap CIs:")
    print(
        region_table[
            ["group", "n", "mean_residual", "residual_ci_low", "residual_ci_high", "verdict"]
        ].to_string(index=False)
    )

    region_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": primary_name,
        "holdout_season": config.HOLDOUT_SEASON,
        "min_support": config.MIN_SUPPORT,
        "bootstrap_samples": config.BOOTSTRAP_SAMPLES,
        "confidence_level": config.CONFIDENCE_LEVEL,
        "global_mean_residual": region_table.attrs["global_mean_residual"],
        "global_mae": region_table.attrs["global_mae"],
        "units": "millions of euros, residual = predicted - actual",
        "regions": region_table.to_dict(orient="records"),
    }
    _dump(RESULTS / "region_stats.json", region_payload)

    _dump(
        RESULTS / "scorecard.json",
        {
            "generated_utc": region_payload["generated_utc"],
            "audit_config": config.AUDIT_CONFIG,
            "primary_model": primary_name,
            "verdict": primary_card.status,
            "models": [card.as_dict() for card in scorecards],
        },
    )

    # ------------------------------------------- proxy-leakage permutation
    # Replaces the README's claim that a low SHAP rank for Passport_Premium is
    # evidence of merit-based inputs. It is not: nationality can enter through
    # league and club. This measures how much of the residual gap each feature
    # actually carries.
    print("\nProxy-leakage test: drop-column refit and between-region permutation (how much of the max regional gap each feature carries):")
    # Uses the raw-fee model so predictions and residuals share one scale.
    # Refit-without-feature on the audited (deflated) model, with paired intervals,
    # plus a between- vs within-region permutation contrast (fta.proxy).
    scale_test = agg.reflate(np.ones(len(split.test_idx)), seasons_col.loc[split.test_idx]).to_numpy()
    leak = proxy_leakage(make_forest, X_train, y_train_def, X_test, y_test_raw, regions_test, scale_test)
    leak.to_csv(RESULTS / "proxy_leakage.csv", index=False)
    print(leak.head(10).to_string(index=False))

    # ------------------------------------------------- notebook techniques
    print("\nFairness techniques (reweighting, hierarchical, balancer, Simpson, conformal, shadow)...")
    techniques = run_techniques(featured, X, split, agg)
    for m in techniques["models"]:
        print(f"  {m['model']:26s} RMSE {m['rmse']:6.2f}  max gap {m['max_gap']:.3f}  {m['status']}")

    # What each technique changed: the model with it against the model without it.
    print("\nTechnique impact (without -> with, on the same scorecard)...")
    techniques["impact"] = run_impact(featured, X, split, agg, X_ten, techniques)
    for slug, p in techniques["impact"]["pairs"].items():
        w, o = p["without"], p["with"]
        print(f"  {slug:26s} RMSE {w['rmse']:6.2f} -> {o['rmse']:6.2f}  "
              f"max gap {w['max_gap']:.3f} -> {o['max_gap']:.3f}  {w['status']} -> {o['status']}")
    _dump(RESULTS / "techniques.json", techniques)

    _dump(
        RESULTS / "run_metadata.json",
        {
                "generated_utc": region_payload["generated_utc"],
                "python": platform.python_version(),
                "packages": {
                    m.__name__: getattr(m, "__version__", "?")
                    for m in (np, pd, __import__("sklearn"))
                },
                "n_transfers_in_scope": int(len(transfers)),
                "n_matched": n_matched,
                "match_rate": float(n_matched / len(transfers)),
                "n_train": int(len(split.train_idx)),
                "n_test": int(len(split.test_idx)),
                "feature_set": PRIMARY_FEATURE_SET,
                "features": list(X.columns),
                "fifa_edition_offset": config.FIFA_EDITION_OFFSET,
            "audit_config": config.AUDIT_CONFIG,
        },
    )

    print(f"\nWrote results to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
