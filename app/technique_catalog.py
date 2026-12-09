"""Every technique as a catalog entry, and the views that show what it changed.

Each technique gets its own page at ``/techniques/<slug>`` (``app/pages/technique.py``)
built from three parts:

* **Where it acts**: a strip of the pipeline with the technique's stage lit.
* **What it changed**: the model with the technique against the model without
  it, on the same 2018 scorecard (``fta.impact``), and a sentence on the role
  it played, written from those numbers.
* **How it works**: the mechanism view from ``app.technique_views``.

All numbers are read from ``results/techniques.json``; the prose is a
template over them, so it follows the results when the pipeline changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import dash_mantine_components as dmc
import plotly.graph_objects as go

from app import data
from app.components import callout, data_table, fmt_meur, fmt_pct, icon, section, stat_tile, verdict_badge
from app.technique_views import (
    MODEL_NAMES,
    _calibration,
    _conformal,
    _explain,
    _frontier,
    _graph,
    _hierarchy,
    _reweighting,
    _shadow,
    _simpson,
    _split,
    _two,
    how_it_works,
)
from app.theme import style_figure, tokens

# ------------------------------------------------------------------ catalog
STAGES = [
    ("join", "Join", "tabler:link"),
    ("split", "Split", "tabler:arrows-split-2"),
    ("features", "Features", "tabler:list-details"),
    ("target", "Target", "tabler:target-arrow"),
    ("training", "Training", "tabler:trees"),
    ("post", "Post-processing", "tabler:adjustments"),
    ("verdict", "Verdict", "tabler:gavel"),
    ("report", "Intervals & explanations", "tabler:chart-bar"),
]

ROLES = {
    "shipped": ("In the audited model", "pitch", "tabler:circle-check"),
    "rejected": ("Tried, not adopted", "gray", "tabler:circle-x"),
    "diagnostic": ("Diagnostic", "orange", "tabler:stethoscope"),
    "interval": ("Shipped as intervals", "cyan", "tabler:arrows-horizontal"),
}

STAGE_COLORS = {"Pre-processing": "blue", "Model selection": "teal", "In-processing": "pitch",
                "Post-processing": "grape", "Evaluation": "orange", "Diagnostics": "orange",
                "Uncertainty": "cyan", "Counterfactual": "red", "Explainability": "yellow"}


@dataclass(frozen=True)
class Technique:
    slug: str
    title: str
    stage: str          # family, for colour and grouping
    acts_on: str        # key in STAGES
    role: str           # key in ROLES
    icon: str
    question: str       # what the technique asks, in one line
    impact: str         # "pair", "verdict_rule", "conformal" or "diagnostic"
    where: str


CATALOG = [
    Technique("temporal-split", "Temporal split", "Pre-processing", "split", "shipped", "tabler:calendar-time",
              "Is the model judged on transfers from a season it never saw?", "pair",
              "fta.features.temporal_split"),
    Technique("leak-free-fifa", "Pre-window FIFA edition", "Pre-processing", "join", "shipped", "tabler:lock",
              "Does the model only see what a club could know before the window opened?", "pair",
              "fta.data.load_fifa · config.FIFA_EDITION_OFFSET"),
    Technique("season-deflation", "Season-deflated target", "Pre-processing", "target", "shipped",
              "tabler:trending-down", "Is market inflation kept out of the player attributes?", "pair",
              "fta.features.FoldSafeAggregates.deflate"),
    Technique("feature-selection", "Cross-validated feature set", "Model selection", "features", "shipped",
              "tabler:list-check", "Which inputs earn their place, judged inside the training seasons?", "pair",
              "scripts/select_model.py · fta.pipeline.EXTENDED_FEATURES"),
    Technique("inverse-frequency-weights", "Inverse-frequency weights", "Pre-processing", "training", "rejected",
              "tabler:scale", "Does giving every region equal weight in training shrink the regional gap?", "pair",
              "fta.techniques.inverse_frequency_weights"),
    Technique("league-error-weights", "League-error weights", "Pre-processing", "training", "rejected",
              "tabler:scale-outline", "Does up-weighting the leagues the model gets wrong help?", "pair",
              "fta.techniques.league_error_weights"),
    Technique("conservative-forest", "Conservative forest", "In-processing", "training", "rejected",
              "tabler:trees", "Does a smoother forest (min_samples_leaf=5) trade accuracy for fairness?", "pair",
              "fta.techniques.run_all"),
    Technique("hierarchical-model", "Hierarchical model", "In-processing", "training", "rejected",
              "tabler:hierarchy-2", "Do per-region residual models remove the regional offsets?", "pair",
              "fta.techniques.hierarchical_predict"),
    Technique("residual-balancer", "Residual balancer", "Post-processing", "post", "rejected",
              "tabler:adjustments", "Does shifting each region by its training error close the gap?", "pair",
              "fta.techniques.residual_balancer"),
    Technique("recalibration", "Linear recalibration", "Post-processing", "post", "rejected",
              "tabler:arrows-diagonal", "Does undoing the forest's compression change the gap?", "pair",
              "fta.techniques.linear_recalibration"),
    Technique("verdict-rule", "Bootstrap intervals + minimum support", "Evaluation", "verdict", "shipped",
              "tabler:chart-candle", "Is a regional gap a finding, or sampling noise?", "verdict_rule",
              "fta.fairness.build_scorecard · group_residual_table"),
    Technique("conformal", "Split-conformal intervals", "Uncertainty", "report", "interval",
              "tabler:arrows-horizontal", "Does the promised 90% coverage hold, for every region?", "conformal",
              "fta.techniques.conformal_by_region · fta.explorer"),
    Technique("simpson", "Simpson's paradox grid", "Diagnostics", "verdict", "diagnostic", "tabler:arrows-shuffle",
              "Does a group's overall sign hold inside fee, league and age strata?", "diagnostic",
              "fta.techniques.paradox_grid"),
    Technique("calibration", "Calibration by fee bin", "Diagnostics", "verdict", "diagnostic", "tabler:target",
              "For players priced alike, do regions actually go for alike?", "diagnostic",
              "fta.techniques.calibration_by_bin"),
    Technique("shadow-model", "Shadow model swap", "Counterfactual", "report", "diagnostic", "tabler:ghost-2",
              "What would origin alone be worth to a model allowed to see it?", "diagnostic",
              "fta.techniques.shadow_counterfactual"),
    Technique("shap-pdp", "SHAP and ALE", "Explainability", "report", "diagnostic", "tabler:chart-bar",
              "Which inputs move the price, and does that differ by region?", "diagnostic",
              "fta.techniques.shap_summary · ale_summary"),
]
BY_SLUG = {t.slug: t for t in CATALOG}

# Techniques that already have a page of their own elsewhere in the app.
ELSEWHERE = [
    ("Join-bias accounting", "Diagnostics", "tabler:link", "Surname-collision and attrition rates by region",
     "/join-bias"),
    ("Proxy-leakage permutation", "Diagnostics", "tabler:route", "Shuffle a feature, re-measure the regional gap",
     "/proxy-leakage"),
    ("Nationality flip", "Counterfactual", "tabler:arrows-exchange", "Change only one transfer's nationality inputs",
     "/counterfactual"),
]

DIAGNOSTIC_ROLE = {
    "simpson": "It decides how far the headline regional numbers can be read. A flagged check means a group's "
               "overall error has the opposite sign in most of its strata, so the headline describes a minority "
               "of that group.",
    "calibration": "It locates the errors behind the headline: whether the regional gap comes from one region's "
                   "curve sitting off the diagonal, or from a slope every region shares.",
    "shadow-model": "It prices the input the audited model was built without. If a region-aware model would pay "
                    "a premium for origin alone, leaving region out of the model is a choice with consequences, "
                    "not a formality.",
    "shap-pdp": "It shows which inputs carry the price, so a feature that leans on one region can be named. It "
                "describes the model, not the market, and cannot by itself clear a proxy: the Proxy leakage page "
                "tests that directly.",
}

MECHANISM = {
    "temporal-split": _split, "inverse-frequency-weights": _reweighting, "league-error-weights": _reweighting,
    "conservative-forest": _frontier, "hierarchical-model": _hierarchy, "residual-balancer": _hierarchy,
    "conformal": _conformal, "recalibration": _calibration, "simpson": _simpson, "calibration": _calibration, "shadow-model": _shadow,
    "shap-pdp": _explain,
}


# ---------------------------------------------------------------- the strip
def pipeline_strip(tech: Technique) -> dmc.Stack:
    """The pipeline as a row of stages, with this technique's stage lit."""
    changes = tech.role in ("shipped", "rejected", "interval")
    color = STAGE_COLORS.get(tech.stage, "pitch")
    items = []
    for i, (key, label, ic) in enumerate(STAGES):
        active = key == tech.acts_on
        items.append(dmc.Paper(
            dmc.Stack([
                dmc.ThemeIcon(icon(ic, 18), size=34, radius="xl", variant="filled" if active else "light",
                              color=color if active else "gray"),
                dmc.Text(label, size="xs", fw=700, ta="center") if active else
                dmc.Text(label, size="xs", fw=500, ta="center", c="dimmed"),
            ], gap=6, align="center"),
            className="pipeline-step" + (" active" if active else ""), withBorder=True, radius="md", p="sm",
        ))
        if i < len(STAGES) - 1:
            items.append(dmc.Box(icon("tabler:chevron-right", 16), className="pipeline-arrow"))
    stage = dict((k, lbl) for k, lbl, _ in STAGES)[tech.acts_on]
    if not changes:
        what = "reads the fitted model at this stage and changes no prediction"
    elif tech.acts_on == "verdict":
        what = "decides the verdict at this stage and changes no prediction"
    elif tech.acts_on == "report":
        what = "wraps each prediction at this stage and leaves the point estimate unchanged"
    else:
        what = "changes the model at this stage"
    return dmc.Stack([
        dmc.Box(items, className="pipeline-strip"),
        dmc.Group([dmc.Badge(stage, color=color, variant="filled", size="sm"),
                   dmc.Text(f"{tech.title} {what}.", size="sm")], gap=8),
    ], gap="sm")


# ------------------------------------------------------------- comparisons
def _delta(without: float, with_: float, lower_is_better: bool, unit: str = " M€", digits: int = 2):
    d = with_ - without
    if abs(d) < 0.5 * 10 ** -digits:
        return dmc.Badge("no change", color="gray", variant="light", size="sm")
    better = (d < 0) == lower_is_better
    return dmc.Badge(f"{d:+.{digits}f}{unit} · {'better' if better else 'worse'}", size="sm", variant="light",
                     color="teal" if better else "red",
                     leftSection=icon("tabler:arrow-down" if d < 0 else "tabler:arrow-up", 12))


def compare_tile(label: str, without: str, with_: str, delta=None) -> dmc.Card:
    return dmc.Card(dmc.Stack([
        dmc.Text(label, size="xs", tt="uppercase", fw=700, c="dimmed"),
        dmc.Group([
            dmc.Text(without, className="compare-without"),
            icon("tabler:arrow-narrow-right", 18),
            dmc.Text(with_, className="compare-with") if isinstance(with_, str) else with_,
        ], gap=8, wrap="nowrap", align="center"),
        delta,
    ], gap=6), className="compare-tile", withBorder=True, padding="md")


def _verdict_tile(without: str, with_: str) -> dmc.Card:
    return dmc.Card(dmc.Stack([
        dmc.Text("Verdict", size="xs", tt="uppercase", fw=700, c="dimmed"),
        dmc.Stack([verdict_badge(without, "sm"), icon("tabler:arrow-narrow-down", 16), verdict_badge(with_, "sm")],
                  gap=2, align="flex-start"),
        dmc.Badge("verdict flips" if without != with_ else "same verdict", size="sm", variant="light",
                  color="yellow" if without != with_ else "gray"),
    ], gap=6), className="compare-tile", withBorder=True, padding="md")


def metric_tiles(w: dict, o: dict) -> dmc.SimpleGrid:
    return dmc.SimpleGrid([
        compare_tile("RMSE", f"{w['rmse']:.2f}", f"{o['rmse']:.2f} M€", _delta(w["rmse"], o["rmse"], True)),
        compare_tile("MAE", f"{w['mae']:.2f}", f"{o['mae']:.2f} M€", _delta(w["mae"], o["mae"], True)),
        compare_tile("R²", f"{w['r2']:.2f}", f"{o['r2']:.2f}", _delta(w["r2"], o["r2"], False, "")),
        compare_tile("Largest regional gap", f"{w['max_gap']:.2f}", f"{o['max_gap']:.2f} M€",
                     _delta(w["max_gap"], o["max_gap"], True)),
        _verdict_tile(w["status"], o["status"]),
    ], cols={"base": 1, "sm": 2, "lg": 5}, spacing="md")


def region_shift(w: dict, o: dict, scheme: str, labels=("without", "with")) -> go.Figure:
    """Each region's mean signed error, without -> with the technique."""
    t = tokens(scheme)
    rw = {r["group"]: r for r in w["regions"]}
    ro = {r["group"]: r for r in o["regions"] if r["n"] >= 5}
    regions = [g for g in ro if g in rw]
    fig = go.Figure()
    for g in regions:
        fig.add_annotation(x=ro[g]["mean_residual"], y=g, ax=rw[g]["mean_residual"], ay=g, xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2,
                           arrowcolor=t["axis"], text="")
    for key, src, sym, color in ((labels[0], rw, "circle-open", t["muted"]), (labels[1], ro, "circle", t["primary"])):
        fig.add_trace(go.Scatter(
            x=[src[g]["mean_residual"] for g in regions], y=regions, mode="markers", name=key,
            marker={"size": 14, "symbol": sym, "color": color, "line": {"width": 2.5, "color": color}},
            customdata=[[src[g]["n"]] for g in regions],
            hovertemplate="%{y}: %{x:+.2f} M€ (n=%{customdata[0]})<extra>" + key + "</extra>",
        ))
    fig.add_vline(x=0, line_color=t["axis"])
    style_figure(fig, scheme, height=110 + 62 * len(regions))
    fig.update_xaxes(title_text="Mean signed error on the holdout, M€ (positive = overvalues)")
    fig.update_yaxes(showgrid=False)
    return fig


def _gap_word(w: dict, o: dict) -> str:
    d = o["max_gap"] - w["max_gap"]
    return "leaves the largest regional gap unchanged" if abs(d) < 0.005 else (
        f"{'shrinks' if d < 0 else 'widens'} the largest regional gap from {fmt_meur(w['max_gap'])} to "
        f"{fmt_meur(o['max_gap'])}")


def _primary(tech: dict) -> dict:
    return next(m for m in tech["models"] if m["model"] == "rf_season_deflated")


def _widest_ci(primary: dict) -> float:
    rows = [r for r in primary["regions"] if str(r["verdict"]).startswith("conclusive")]
    return max(r["residual_ci_high"] - r["residual_ci_low"] for r in rows)


# ------------------------------------------------------------- the stories
def story(slug: str, tech: dict) -> tuple[str, str, str]:
    """(title, text, callout kind): the role the technique played, from its numbers."""
    imp = tech["impact"]
    if slug in imp["pairs"]:
        p = imp["pairs"][slug]
        w, o = p["without"], p["with"]
    thr = data.scorecard()["audit_config"]["thresholds"]["bias_gap"]

    if slug == "temporal-split":
        acc = "more accurate" if w["rmse"] < o["rmse"] else "less accurate"
        fair = "fairer" if w["max_gap"] < o["max_gap"] else "less fair"
        return ("It decides what the audit may claim", (
            f"Scored on the notebook's stratified random split, the same forest reports RMSE {w['rmse']:.2f} M€, "
            f"R² {w['r2']:.2f} and a largest regional gap of {fmt_meur(w['max_gap'])}: {w['status']}. "
            f"{p['holdout_rows_in_train']} of its training rows are 2018 transfers, so it has seen the season it is "
            f"tested on. Judged on the unseen 2018 window instead, it is RMSE {o['rmse']:.2f} and gap "
            f"{fmt_meur(o['max_gap'])}: {o['status']}. The split changes no tree in the model. It changes what can "
            f"be claimed: the random split makes the model look {acc} and {fair} than it is on next season's "
            f"transfers. (Test sets differ: {p['n_without']} random rows against {p['n_with']} 2018 rows.)"), "warn")
    if slug == "leak-free-fifa":
        flip = (f"Closing this leak alone turns {w['status']} into {o['status']}. "
                if w["status"] != o["status"] else "")
        return ("The largest single correction in the audit", (
            f"Joined to the FIFA edition released after the move, the model reads the buying club and the new "
            f"contract. It scores RMSE {w['rmse']:.2f} M€, R² {w['r2']:.2f} and a largest regional gap of "
            f"{fmt_meur(w['max_gap'])} on {p['n_without']} holdout transfers. With the edition released before the "
            f"window: RMSE {o['rmse']:.2f}, R² {o['r2']:.2f}, gap {fmt_meur(o['max_gap'])} on {p['n_with']}. "
            f"{flip}The leaked inputs made every region look accurately priced, which hid the gap. The fix also "
            f"costs rows: {p['n_matched_without']} matched transfers become {p['n_matched_with']}, because the "
            "pre-move edition must find the player at his selling club."), "warn")
    if slug == "season-deflation":
        med = ", ".join(f"{m['season']} {m['median']:.1f}" for m in p["season_median"])
        cost = o["rmse"] - w["rmse"]
        return ("Kept for what it prevents, not for a better score", (
            f"On raw fees the forest scores RMSE {w['rmse']:.2f} M€ and gap {fmt_meur(w['max_gap'])}; on "
            f"season-deflated fees RMSE {o['rmse']:.2f} and gap {fmt_meur(o['max_gap'])}, "
            f"{'a cost' if cost > 0 else 'a gain'} of {abs(cost):.2f} M€ RMSE on 2018. The training-season median "
            f"fee runs {med} M€, and season is not an input. Without deflation that swing has nowhere to go but "
            "into the player attributes, so a 2017 player looks worth more than an identical 2015 one. Deflation "
            "keeps the drift out of the attributes the audit then breaks down by region."), "info")
    if slug == "feature-selection":
        added = [f for f in p["features_with"] if f not in p["features_without"]]
        dropped = [f for f in p["features_without"] if f not in p["features_with"]]
        return ("Better on both axes, chosen without the holdout", (
            f"The original ten factors score RMSE {w['rmse']:.2f} M€ and gap {fmt_meur(w['max_gap'])} on 2018; "
            f"the cross-validated set scores {o['rmse']:.2f} and {fmt_meur(o['max_gap'])}. It adds "
            f"{', '.join(added)} and drops {', '.join(dropped)}. The choice was made on rolling-origin CV inside "
            "2015-17 with a one-SE rule (ties broken by the smaller region-vs-rest gap), so 2018 confirms it rather "
            "than picks it. Adding Passport_Premium scores within one SE of the best, but nationality-derived "
            "inputs are not auto-selected, so the one explicit nationality flag stays out."), "good" if o["rmse"] < w["rmse"] else "info")
    if slug in ("inverse-frequency-weights", "league-error-weights", "conservative-forest"):
        base = "the audited model"
        d_rmse = o["rmse"] - w["rmse"]
        text = (f"Against {base}, it {_gap_word(w, o)} and moves RMSE by {d_rmse:+.2f} M€; the verdict stays "
                f"{o['status']}." if w["status"] == o["status"] else
                f"Against {base}, it {_gap_word(w, o)} and moves RMSE by {d_rmse:+.2f} M€; the verdict goes "
                f"{w['status']} → {o['status']}.")
        widest = _widest_ci(_primary(tech))
        text += (f" A gap change of {abs(o['max_gap'] - w['max_gap']):.2f} M€ is a small fraction of the "
                 f"{widest:.1f} M€ width of the widest conclusive regional interval, so this season cannot tell it "
                 "from noise. ")
        if slug == "inverse-frequency-weights":
            rw = tech["reweighting"]["inverse_frequency"]
            text += (f"It also cuts the effective sample from {rw['n']} rows to about {rw['effective_n']:.0f}. "
                     "Not adopted: equal weight for every region does not buy a smaller gap here.")
        elif slug == "league-error-weights":
            text += "Not adopted: the gain is within noise and it costs accuracy."
        else:
            prim = _primary(tech)
            cons = next((m for m in tech["models"] if m["model"] == "rf_conservative"), None)
            if cons is not None and "pred_sd" in cons:
                text += (f"It is a tuning change, not a fairness method: larger leaves compress predictions (spread "
                         f"{cons['pred_sd']:.1f} vs {prim['pred_sd']:.1f} M€ for the audited model, actual fees "
                         f"{prim['actual_sd']:.1f}), which pulls every region's mean toward the middle and shrinks "
                         "gaps mechanically. ")
            text += "Not adopted: smoothing the forest costs accuracy for a gap change inside noise."
        return ("Measured, and not adopted", text, "info")
    if slug == "recalibration":
        r = tech.get("recalibration", {})
        return ("Better accuracy, same gap: a calibration fix, not a fairness one", (
            f"The audited forest's out-of-bag predictions are too compressed: a line fitted to them gives slope "
            f"{r.get('slope', float('nan')):.2f} (1 would be calibrated), so the forest under-prices dear players "
            f"and over-prices cheap ones. Stretching every prediction by that line moves RMSE "
            f"{w['rmse']:.2f} → {o['rmse']:.2f} M€ and the largest gap {fmt_meur(w['max_gap'])} → "
            f"{fmt_meur(o['max_gap'])}: {o['status']}. The stretch is the same for every region, so it cannot "
            "close a regional gap. Not adopted as the audited model, to keep the audited predictions those of "
            "the forest itself; reported because it shows the compression is global."), "info")
    if slug in ("hierarchical-model", "residual-balancer"):
        under = o["max_gap"] <= thr
        return ("Closes the gap, at a price the audit will not pay by default", (
            f"It {_gap_word(w, o)}{' (under the ' + f'{thr:.1f} M€ threshold' + ')' if under else ''} and moves RMSE "
            f"by {o['rmse'] - w['rmse']:+.2f} M€: verdict {w['status']} → {o['status']}. Not adopted as the audited "
            "model because it needs each player's region at prediction time, which is explicit disparate "
            "treatment, and its correction is learned from 2015-17 offsets that one season of agreement does not "
            "show will repeat. It is the strongest evidence in the audit that the gap is a regional offset a "
            "model could remove, if that policy were chosen."
            + (_balancer_stability_text(tech) if slug == "residual-balancer" else "")), "warn")
    if slug == "verdict-rule":
        v = imp["verdict_rule"]
        nw, nv = v["without"], v["with"]
        br = "; ".join(f"{b['group']} {b['gap']:+.2f} M€, CI [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]"
                       for b in nv["breaching"])
        return ("It turns a FAIL into an honest UNDETERMINED" if nw["status"] != nv["status"] else
                "It sets the bar a gap must clear", (
            f"Read off point estimates over every group with n ≥ 5, as the notebook did, the verdict is "
            f"{nw['status']}: the largest gap is {fmt_meur(nw['max_gap'])} for {nw['worst_group']} "
            f"(n = {nw['worst_n']}), against a {v['threshold']:.1f} M€ threshold. The audit's rule counts only the "
            f"{nv['groups_counted']} groups with n ≥ 30, measures each group against the rest of the holdout "
            "(not against an overall mean the group itself pulls), and calls a breach a finding only if the "
            "BCa bootstrap interval of that gap, widened for the number of groups tested, excludes zero. The "
            f"breaching groups ({br}) do not clear it, so the verdict is {nv['status']}. Same model, same "
            "predictions: the rule alone changes the conclusion."), "warn")
    if slug == "conformal":
        c = imp["conformal"]
        lv = int(c["level"] * 100)
        top_w, top_r = c["without"]["by_band"][-1]["coverage"], c["with"]["by_band"][-1]["coverage"]
        return ("The interval shipped with every prediction", (
            f"Built from the forest's in-sample residuals, a {lv}% interval covers "
            f"{fmt_pct(c['in_sample']['coverage'])} of 2018 transfers: a forest fits its own rows closely. "
            f"Out-of-bag residuals fix the level: a constant ± band covers {fmt_pct(c['without']['coverage'])}, "
            f"but it over-covers cheap players, covers {fmt_pct(top_w, 0)} of the most expensive fifth, and puts "
            f"the lower bound at 0 for {c['without']['zero_lower_bounds']} of 191 transfers. The audited interval "
            "scales with the prediction (out-of-bag relative errors |y − f| / f), so it is narrow for a 5 M€ "
            f"player and wide for a 60 M€ one: {fmt_pct(c['with']['coverage'])} overall, {fmt_pct(top_r, 0)} for "
            f"the top fifth, mean width {fmt_meur(c['with']['mean_width'], digits=1)}, "
            f"{c['with']['zero_lower_bounds']} zero floors. The same construction gives the 80% interval on the "
            "Explore a prediction page."), "good")
    return ("Changes no prediction", DIAGNOSTIC_ROLE[slug], "info")


def _balancer_stability_text(tech: dict) -> str:
    stab = tech.get("balancer_stability") or []
    flips = []
    for region in sorted({r["region"] for r in stab}):
        signs = {(r["mean_residual"] > 0) - (r["mean_residual"] < 0) for r in stab if r["region"] == region and r.get("n", 30) >= 10}
        if len(signs) > 1:
            flips.append(region)
    if not flips:
        return ""
    return (f" Season by season the offsets it learns are not stable: {', '.join(flips)} switch sign between "
            "2015, 2016 and 2017, so the correction is shrunk toward zero (n / (n + 30)), and it optimises the "
            "same statistic the scorecard grades, which makes its PASS close to automatic.")


def headline(slug: str, tech: dict) -> str:
    """One short measured line for a catalog card."""
    imp = tech["impact"]
    if slug in imp["pairs"]:
        w, o = imp["pairs"][slug]["without"], imp["pairs"][slug]["with"]
        line = f"gap {w['max_gap']:.2f} → {o['max_gap']:.2f} M€ · RMSE {w['rmse']:.2f} → {o['rmse']:.2f}"
        return line + (f" · {w['status']} → {o['status']}" if w["status"] != o["status"] else "")
    if slug == "verdict-rule":
        v = imp["verdict_rule"]
        return f"verdict {v['without']['status']} → {v['with']['status']} on the same predictions"
    if slug == "conformal":
        c = imp["conformal"]
        return (f"90% coverage {fmt_pct(c['in_sample']['coverage'], 0)} in-sample → "
                f"{fmt_pct(c['with']['coverage'], 0)} relative OOB · top fifth {fmt_pct(c['with']['by_band'][-1]['coverage'], 0)}")
    return "diagnostic · changes no prediction"


# ------------------------------------------------- impact panels by kind
def impact_panel(t: Technique, tech: dict, scheme: str):
    title, text, kind = story(t.slug, tech)
    role = callout(title, text, kind)
    imp = tech["impact"]
    if t.impact == "pair":
        p = imp["pairs"][t.slug]
        return dmc.Stack([
            dmc.Group([dmc.Text("Without", fw=700, size="sm"), dmc.Text(p["without"]["description"], size="sm",
                                                                        c="dimmed")], gap=8),
            metric_tiles(p["without"], p["with"]),
            _two(section("Each region, without → with", "Hollow: without the technique. Filled: with it.",
                         _graph(region_shift(p["without"], p["with"], scheme))), role, (7, 5)),
        ], gap="md")
    if t.impact == "verdict_rule":
        v = imp["verdict_rule"]
        return dmc.Stack([
            dmc.SimpleGrid([
                _verdict_tile(v["without"]["status"], v["with"]["status"]),
                compare_tile("Groups that count", str(v["without"]["groups_counted"]), str(v["with"]["groups_counted"])),
                compare_tile("Largest gap counted", f"{v['without']['max_gap']:.2f}", f"{v['with']['max_gap']:.2f} M€"),
            ], cols={"base": 1, "sm": 3}, spacing="md"),
            _two(section("Every region's gap against the bar", "Gap to the rest of the holdout. Whiskers: BCa "
                         "interval, Bonferroni-adjusted. Grey: n < 30, cannot count.",
                         _graph(_verdict_chart(tech, scheme))), role, (7, 5)),
        ], gap="md")
    if t.impact == "conformal":
        c = imp["conformal"]
        return dmc.Stack([
            dmc.SimpleGrid([
                compare_tile("Coverage, 90% promised", fmt_pct(c["in_sample"]["coverage"]), fmt_pct(c["with"]["coverage"]),
                             _delta(abs(c["in_sample"]["coverage"] - c["level"]) * 100,
                                    abs(c["with"]["coverage"] - c["level"]) * 100, True, " pts from target", 1)),
                compare_tile("Coverage, most expensive fifth", fmt_pct(c["without"]["by_band"][-1]["coverage"]),
                             fmt_pct(c["with"]["by_band"][-1]["coverage"]), "constant ± band → relative"),
                compare_tile("Lower bound at 0 €", str(c["without"]["zero_lower_bounds"]),
                             str(c["with"]["zero_lower_bounds"]), "constant ± band → relative"),
            ], cols={"base": 1, "sm": 3}, spacing="md"),
            _two(section("Coverage by predicted-fee fifth", "Grey: in-sample residuals. Light: constant band from "
                         "out-of-bag residuals. Green: relative out-of-bag interval (audited).",
                         _graph(_coverage_chart(c, scheme))), role, (7, 5)),
        ], gap="md")
    return role


def _verdict_chart(tech: dict, scheme: str) -> go.Figure:
    t = tokens(scheme)
    v = tech["impact"]["verdict_rule"]
    primary = _primary(tech)
    rows = sorted((r for r in primary["regions"] if r["n"] >= 5), key=lambda r: r["residual_gap"])
    thr = v["threshold"]
    fig = go.Figure()
    fig.add_vrect(x0=-thr, x1=thr, fillcolor=t["band"], line_width=0, layer="below")
    for edge in (-thr, thr):
        fig.add_vline(x=edge, line_dash="dash", line_color=t["negative"], line_width=1)
    counts = [str(r["verdict"]).startswith("conclusive") for r in rows]
    fig.add_trace(go.Scatter(
        x=[r["residual_gap"] for r in rows], y=[f"{r['group']} (n={r['n']})" for r in rows], mode="markers",
        marker={"size": 14, "color": [t["primary"] if c else t["muted"] for c in counts]},
        error_x={"type": "data", "symmetric": False,
                 "array": [(r["gap_ci_high"] - r["residual_gap"]) if r["gap_ci_high"] is not None else 0
                           for r in rows],
                 "arrayminus": [(r["residual_gap"] - r["gap_ci_low"]) if r["gap_ci_low"] is not None else 0
                                for r in rows],
                 "color": t["text_secondary"], "thickness": 1.5},
        hovertemplate="%{y}: gap %{x:+.2f} M€<extra></extra>", showlegend=False,
    ))
    fig.add_vline(x=0, line_color=t["axis"])
    fig.add_annotation(x=thr, y=1, yref="paper", text=f"±{thr:.1f} M€ threshold", showarrow=False,
                       xanchor="left", font={"color": t["negative"], "size": 11})
    style_figure(fig, scheme, height=120 + 60 * len(rows))
    fig.update_xaxes(title_text="Mean residual minus the rest of the holdout, M€")
    fig.update_yaxes(showgrid=False)
    return fig


def _coverage_chart(c: dict, scheme: str) -> go.Figure:
    t = tokens(scheme)
    fig = go.Figure()
    names = ["cheapest", "2nd", "3rd", "4th", "most expensive"]
    for key, label, color in (("in_sample", "in-sample residuals", t["muted"]),
                              ("without", "constant band, OOB", t["series3"]),
                              ("with", "relative, OOB (audited)", t["primary"])):
        rows = c[key]["by_band"]
        fig.add_trace(go.Bar(x=[names[r["band"]] if r["band"] < len(names) else str(r["band"]) for r in rows],
                             y=[r["coverage"] for r in rows], name=label,
                             marker={"color": color, "cornerradius": 4},
                             customdata=[[r["n"], r["mean_width"]] for r in rows],
                             hovertemplate="%{x} fifth: %{y:.0%} (n=%{customdata[0]}, width "
                                           "%{customdata[1]:.1f} M€)<extra>" + label + "</extra>"))
    fig.add_hline(y=c["level"], line_dash="dot", line_color=t["text_secondary"],
                  annotation_text=f"promised {int(c['level'] * 100)}%", annotation_position="right")
    style_figure(fig, scheme, height=360)
    fig.update_layout(barmode="group", margin={"r": 90}, legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_xaxes(title_text="Predicted fee fifth, 2018 holdout")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    return fig


# --------------------------------------------- mechanisms without a tab view
def _leak_mechanism(tech: dict, scheme: str):
    p = tech["impact"]["pairs"]["leak-free-fifa"]
    rows = [
        ["FIFA edition after the move", "Season S joined to FIFA S+1, released after the window: the FIFA club "
         "is often the buying club and the contract is the new deal.", "FIFA S, released the September before "
         "the window"],
        ["League strength fitted on the fold", "A row's league strength included its own fee and later seasons' "
         "fees.", "As-of strength: median of the three prior seasons, shrunk toward the market"],
        ["Pooled league labels", "One label covered several countries; home-nation moves were miscounted.",
         "Country by club for shared labels, FIFA spellings"],
        ["Age from the snapshot", "Age as of the FIFA snapshot, not the move.", "Age from the transfer record"],
    ]
    return dmc.Stack([
        how_it_works(
            "A model should only see what a club could know before the transfer window opens. Four inputs broke "
            "that rule; all four are fixed in the audited pipeline. The comparison above reverts the largest one, "
            "the FIFA edition, and keeps the other three fixes, so it isolates that one leak.",
            code="FIFA edition Y ships in September Y-1  ⇒  season S may use FIFA S, never S+1\n"
                 "strength(key, S) = median fee(key, S-3..S-1) / market median, shrunk by n / (n + 5)",
            where="fta.data.load_fifa · fta.features.asof_strength · fta.leagues",
        ),
        dmc.SimpleGrid([
            stat_tile("Matched transfers, post-move join", str(p["n_matched_without"])),
            stat_tile("Matched transfers, pre-window join", str(p["n_matched_with"]),
                      "selling clubs FIFA did not carry drop out"),
        ], cols={"base": 1, "sm": 2}, spacing="md"),
        data_table(["Leak", "What the model saw", "Fix"], rows),
    ], gap="lg")


def _deflation_mechanism(tech: dict, scheme: str):
    t = tokens(scheme)
    p = tech["impact"]["pairs"]["season-deflation"]
    med = p["season_median"]
    fig = go.Figure(go.Bar(x=[str(m["season"]) for m in med], y=[m["median"] for m in med],
                           marker={"color": t["series3"], "cornerradius": 4},
                           text=[f"{m['median']:.1f}" for m in med], textposition="outside",
                           hovertemplate="%{x}: median %{y:.1f} M€<extra></extra>"))
    style_figure(fig, scheme, height=300)
    fig.update_yaxes(title_text="Median fee, training rows, M€", rangemode="tozero")
    return dmc.Stack([
        how_it_works(
            "Each training fee is divided by its season's median fee (fitted on training rows only), the forest "
            "learns on that unitless target, and predictions are multiplied back by the season's median. A "
            "season the model has not seen, such as 2018, uses the training-wide median.",
            code="y_deflated = fee / median_fee(season)        ŷ = f(x) × median_fee(season)",
            where="fta.features.FoldSafeAggregates.deflate · reflate",
        ),
        section("The drift it removes", "Season is not an input, so this swing would otherwise be read as player "
                "quality.", _graph(fig)),
    ], gap="lg")


def _selection_mechanism(tech: dict, scheme: str):
    t = tokens(scheme)
    try:
        ms_all = data.model_selection()
    except data.ResultsMissing as exc:
        return callout("Model-selection results not found", str(exc), "warn")
    has_se = "mae_se_vs_best" in ms_all.columns
    figs = []
    for stage, label in (("features", "features"), ("model", "model")):
        ms = ms_all[ms_all["stage"] == stage].copy()
        if ms.empty:
            continue
        ms["label"] = ms["features"] if stage == "features" else ms["model"] + " · " + ms["target"]
        ms = ms.sort_values("cv_mae", ascending=False)
        colors = []
        for r in ms.itertuples():
            if has_se and r.selected:
                colors.append(t["primary"])
            elif has_se and r.within_1se:
                colors.append(t["series3"])
            else:
                colors.append(t["muted"])
        fig = go.Figure(go.Bar(
            y=ms["label"], x=ms["cv_mae"], orientation="h",
            marker={"color": colors, "cornerradius": 3},
            error_x={"type": "data", "array": ms["mae_se_vs_best"].tolist(), "color": t["text_secondary"],
                     "thickness": 1.2} if has_se else None,
            customdata=ms[["cv_gap_vs_rest" if has_se else "cv_max_region_gap", "fold_mae"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>CV MAE %{x:.2f} M€ · folds %{customdata[1]}<br>"
                          "CV region-vs-rest gap %{customdata[0]:.2f}<extra></extra>",
        ))
        style_figure(fig, scheme, height=80 + 34 * len(ms))
        fig.update_xaxes(title_text="Cross-validated MAE, M€ (whisker: paired SE vs the best)",
                         range=[ms["cv_mae"].min() * 0.96, ms["cv_mae"].max() * 1.02])
        fig.update_yaxes(showgrid=False, automargin=True)
        figs.append((label, ms, fig))
    notes = []
    if has_se:
        for label, ms, _ in figs:
            sel = ms[ms["selected"]]
            ship = ms[ms["shipped"]] if "shipped" in ms else ms.iloc[0:0]
            if len(sel) and len(ship) and sel.index[0] != ship.index[0]:
                notes.append(f"At the {label} stage the rule picks {sel['label'].iloc[0]} and the audited model "
                             f"uses {ship['label'].iloc[0]}: both are within one SE, so the difference is a recorded "
                             "decision (keeping the forest the rest of the audit is built on), not a CV result.")
            elif len(sel):
                notes.append(f"At the {label} stage the rule picks {sel['label'].iloc[0]}, which is what ships.")
    return dmc.Stack([
        how_it_works(
            "Features and model were chosen by rolling-origin cross-validation inside the training seasons: fit on "
            "2015, score 2016; fit on 2015-16, score 2017. The 2018 holdout played no part. Two folds give no "
            "usable fold-to-fold error, so each candidate's MAE gets a paired standard error against the best over "
            "the ~390 validation transfers. Candidates within one SE of the best are tied on accuracy; among them "
            "the smallest region-vs-rest gap wins. A candidate that adds a nationality-derived input (the passport "
            "flag) is scored but never auto-selected.",
            code="cv_mae = mean( MAE(2015 → 2016), MAE(2015-16 → 2017) )\n"
                 "SE_c = sd_i( |e_c,i| − |e_best,i| ) / √n      tied ⇔ cv_mae_c − cv_mae_best ≤ SE_c\n"
                 "selected = argmin_{tied, eligible} max_g |mean resid(g) − mean resid(rest)|",
            where="scripts/select_model.py → results/model_selection.csv",
        ),
        *([callout("What the rule decided", " ".join(notes), "info")] if notes else []),
        _two(*[section(f"Candidates, {label} stage", "Green: selected by the one-SE rule. Light: within one SE. "
                       "Grey: worse than the best by more than one SE.", _graph(fig)) for label, _, fig in figs])
        if len(figs) == 2 else section("Candidates", None, _graph(figs[0][2])),
    ], gap="lg")


def _verdict_mechanism(tech: dict, scheme: str):
    cfg = data.scorecard()["audit_config"]
    return how_it_works(
        f"Each group is compared with the rest of the holdout, not with an overall mean it helps make up (West "
        f"Europe is 57% of the holdout). The gap gets a BCa bootstrap interval over {cfg['bootstrap_samples']:,} "
        f"resamples at level 1 − 0.05 / k, where k is the number of groups with n ≥ {cfg['min_support']} "
        "(Bonferroni), and only those groups count toward the verdict. A gap above the threshold is a FAIL only "
        "if its adjusted interval excludes zero; above the threshold but containing zero is UNDETERMINED. The "
        "protocol declared the support and interval rules from the start; the notebook implemented neither. The "
        "gap is also reported relative to the mean fee, so a 2.6 M€ gap reads as about 18% of a typical fee.",
        code="gap(g) = mean_resid(g) − mean_resid(not g)          counted ⇔ n_g ≥ 30\n"
             "FAIL ⇔ ∃ counted g: |gap(g)| > threshold  ∧  0 ∉ BCa_{1−0.05/k}(gap(g))",
        where="fta.fairness.bootstrap_diff_ci · group_residual_table · build_scorecard",
    )


MECHANISM.update({"leak-free-fifa": _leak_mechanism, "season-deflation": _deflation_mechanism,
                  "feature-selection": _selection_mechanism, "verdict-rule": _verdict_mechanism})


# --------------------------------------------------------- the overview chart
def impact_overview(tech: dict, scheme: str) -> go.Figure:
    """Largest regional gap and RMSE, without → with, for every technique that changes a model."""
    from plotly.subplots import make_subplots

    t = tokens(scheme)
    pairs = tech["impact"]["pairs"]
    order = [c for c in CATALOG if c.slug in pairs]
    names = [c.title for c in order]
    thr = data.scorecard()["audit_config"]["thresholds"]["bias_gap"]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Largest regional gap, M€ (lower = fairer)", "RMSE, M€ (lower = more accurate)"))
    role_color = {"shipped": t["primary"], "rejected": t["series3"]}
    for col, key in ((1, "max_gap"), (2, "rmse")):
        for c, name in zip(order, names):
            w, o = pairs[c.slug]["without"][key], pairs[c.slug]["with"][key]
            fig.add_annotation(x=o, y=name, ax=w, ay=name, xref=f"x{col}", yref="y", axref=f"x{col}", ayref="y",
                               showarrow=True, arrowhead=3, arrowsize=1, arrowwidth=2, arrowcolor=t["axis"], text="")
        fig.add_trace(go.Scatter(x=[pairs[c.slug]["without"][key] for c in order], y=names, mode="markers",
                                 name="without", showlegend=col == 1,
                                 marker={"size": 11, "symbol": "circle-open", "color": t["muted"],
                                         "line": {"width": 2}},
                                 hovertemplate="%{y}: %{x:.2f}<extra>without</extra>"), row=1, col=col)
        fig.add_trace(go.Scatter(x=[pairs[c.slug]["with"][key] for c in order], y=names, mode="markers",
                                 name="with", showlegend=col == 1,
                                 marker={"size": 13, "color": [role_color[c.role] for c in order]},
                                 hovertemplate="%{y}: %{x:.2f}<extra>with</extra>"), row=1, col=col)
    fig.add_vline(x=thr, line_dash="dash", line_color=t["negative"], row=1, col=1,
                  annotation_text=f"threshold {thr:.1f}", annotation_position="bottom right",
                  annotation_font={"color": t["negative"], "size": 11})
    style_figure(fig, scheme, height=140 + 44 * len(order))
    fig.update_layout(margin={"t": 40, "b": 70}, legend={"orientation": "h", "y": -0.06, "yanchor": "top", "x": 0})
    fig.update_yaxes(autorange="reversed", showgrid=False)
    for ann in fig.layout.annotations:
        if ann.text and "M€" in ann.text:
            ann.font = {"color": t["text_secondary"], "size": 13}
    return fig


__all__ = ["BY_SLUG", "CATALOG", "ELSEWHERE", "MECHANISM", "MODEL_NAMES", "ROLES", "STAGE_COLORS", "Technique",
           "headline", "impact_overview", "impact_panel", "pipeline_strip", "story"]
