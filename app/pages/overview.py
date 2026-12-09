"""Audit scorecard: the computed verdict and the protocol it was judged against."""

from __future__ import annotations

from datetime import datetime

import dash
import dash_mantine_components as dmc

from app import data
from app.components import (
    callout,
    data_table,
    fmt_meur,
    fmt_pct,
    pitch_hero,
    section,
    stat_tile,
    verdict_badge,
)

dash.register_page(__name__, path="/", name="Scorecard", order=1, section="Audit",
                   icon="tabler:clipboard-check", nav_hint="Verdict and protocol")

MODEL_LABELS = {
    "rf_season_deflated": "Random Forest · season-deflated fee (primary)",
    "rf_raw_fee": "Random Forest · raw fee",
    "rf_ten_factors_deflated": "Random Forest · original ten factors (comparison)",
}

VERDICT_MEANING = {
    "PASS": "A PASS here means no disparity was detected at this sample size. It does not mean the "
            "model is proven fair.",
    "UNDETERMINED": "UNDETERMINED means a group's gap to the rest of the holdout breaches the threshold "
                    "but its adjusted interval still contains zero: the gap may be real, and this sample "
                    "cannot tell. It is not a pass.",
    "FAIL": "A FAIL means an adequately-powered group's gap to the rest exceeds the threshold and its "
            "adjusted interval excludes zero.",
}


def _ratio_badge(value: float, threshold: float):
    within = value <= threshold
    return dmc.Badge("within" if within else "breach", color="teal" if within else "red",
                     variant="light", size="sm")


def layout(**_):
    try:
        card = data.scorecard()
        regions = data.region_stats()
        meta = data.run_metadata()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    primary = data.primary_model_card()
    cfg = card["audit_config"]
    thr = cfg["thresholds"]
    generated = datetime.fromisoformat(card["generated_utc"]).strftime("%d %b %Y, %H:%M UTC")
    n_groups = primary["n_conclusive_groups"] + primary["n_inconclusive_groups"]
    conclusive = [r for r in regions["regions"] if str(r["verdict"]).startswith("conclusive")]

    hero = dmc.Card(
        dmc.Grid(
            [
                dmc.GridCol(
                    dmc.Stack(
                        [
                            dmc.Group([dmc.Text("Audit verdict", fw=600, c="dimmed", size="sm"),
                                       verdict_badge(card["verdict"], "xl")], gap="sm"),
                            dmc.Text(primary["recommendation"], size="lg", fw=500),
                            dmc.Text(f"Basis: {primary['basis']}. Primary model: "
                                     f"{MODEL_LABELS.get(card['primary_model'], card['primary_model'])}.",
                                     size="sm", c="dimmed"),
                        ],
                        gap="xs",
                    ),
                    span={"base": 12, "md": 8},
                ),
                dmc.GridCol(
                    dmc.Stack(
                        [
                            dmc.Text("Computed by scripts/run_audit.py", size="xs", c="dimmed"),
                            dmc.Text(generated, size="sm", fw=500),
                            dmc.Text(f"Holdout season {cfg['holdout_season']} · trained on "
                                     f"{', '.join(map(str, cfg['train_seasons']))}", size="sm"),
                            dmc.Text(f"{meta['n_test']} held-out transfers · {meta['n_train']} training",
                                     size="sm"),
                        ],
                        gap=4,
                    ),
                    span={"base": 12, "md": 4},
                ),
            ],
            align="center",
        ),
        mb="lg",
    )

    tiles = dmc.SimpleGrid(
        [
            stat_tile("Max residual gap", fmt_meur(primary["max_signed_residual_gap"]),
                      f"Threshold {fmt_meur(thr['bias_gap'], digits=1)} · conclusive groups only",
                      _ratio_badge(primary["max_signed_residual_gap"], thr["bias_gap"])),
            stat_tile("Max MAE ratio", f"{primary['max_mae_ratio']:.2f}×",
                      f"Threshold {thr['mae_ratio']:.1f}× the global MAE",
                      _ratio_badge(primary["max_mae_ratio"], thr["mae_ratio"])),
            stat_tile("Holdout MAE", fmt_meur(primary["mae"]),
                      f"RMSE {fmt_meur(primary['rmse'])} · R² {primary['r2']:.2f}"),
            stat_tile("Groups with enough data", f"{primary['n_conclusive_groups']} of {n_groups}",
                      f"Minimum support n ≥ {cfg['min_support']} on the holdout"),
        ],
        cols={"base": 1, "sm": 2, "lg": 4},
        spacing="lg",
        mb="lg",
    )

    global_res = regions["global_mean_residual"]
    reading = callout(
        "How to read this verdict",
        dmc.Stack(
            [
                dmc.Text(
                    f"The global mean residual is {fmt_meur(global_res, signed=True)}. Any error the "
                    "model makes for everyone is a calibration problem, not a fairness one, so each "
                    "region is compared with the rest of the holdout, not with zero. The interval of that "
                    "gap is BCa and widened for the number of regions tested."
                ),
                dmc.Text(
                    f"Only {len(conclusive)} region(s) "
                    f"({', '.join(r['group'] for r in conclusive) or 'none'}) have enough held-out "
                    "transfers to support a claim. " + VERDICT_MEANING.get(card["verdict"], ""), ),
                dmc.Text("The well-evidenced problems are in the data joins. See Join bias."),
            ],
            gap=6,
        ),
        "info",
    )

    models = section(
        "Model comparison",
        "Every model is scored on the same held-out season and the same groups.",
        data_table(
            ["Model", "MAE", "RMSE", "R²", "Max residual gap", "Max MAE ratio", "Verdict"],
            [
                [MODEL_LABELS.get(m["model"], m["model"]), fmt_meur(m["mae"]), fmt_meur(m["rmse"]),
                 f"{m['r2']:.3f}", fmt_meur(m["max_signed_residual_gap"]), f"{m['max_mae_ratio']:.2f}×",
                 verdict_badge(m["status"], "sm")]
                for m in card["models"]
            ],
            numeric_cols={1, 2, 3, 4, 5},
        ),
    )

    protocol = section(
        "Audit protocol",
        "Declared before the analysis, in src/fta/config.py. Nothing on this page is transcribed by hand.",
        data_table(
            ["Rule", "Value"],
            [
                ["Minimum support for a finding", f"n ≥ {cfg['min_support']}"],
                ["Minimum to report at all", f"n ≥ {cfg['min_reportable']}"],
                ["Residual-gap threshold", fmt_meur(thr["bias_gap"], digits=1)],
                ["MAE-ratio threshold", f"{thr['mae_ratio']:.1f}×"],
                ["Bootstrap resamples", f"{cfg['bootstrap_samples']:,}"],
                ["Confidence level", fmt_pct(cfg["confidence_level"], 0)],
                ["Join match rate", fmt_pct(meta["match_rate"])
                 + f" ({meta['n_matched']} of {meta['n_transfers_in_scope']})"],
                ["Random seed", str(cfg["random_seed"])],
            ],
        ),
    )

    return dmc.Stack(
        [
            pitch_hero("Full-time · audit scorecard",
                       "Same error for every player?",
                       "Does the transfer-fee model make the same size of error for every origin region? "
                       f"Judged on {meta['n_test']} transfers from the {cfg['holdout_season']} window it never saw."),
            hero,
            tiles,
            reading,
            dmc.SimpleGrid([models, protocol], cols={"base": 1, "lg": 2}, spacing="lg"),
        ],
        gap="lg",
    )
