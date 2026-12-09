"""Mechanism views for every technique: what it computes and what it saw.

Shared by the Techniques overview and the per-technique pages
(``/techniques/<slug>``). Nothing is computed here: the numbers come from
``results/techniques.json``, written by ``scripts/run_audit.py`` via
``fta.techniques`` (how each technique works) and ``fta.impact`` (what it
changed).
"""

from __future__ import annotations

import dash_mantine_components as dmc
import numpy as np
import plotly.graph_objects as go
from dash import dcc
from plotly.subplots import make_subplots

from app import data
from app.components import (
    callout,
    data_table,
    fmt_meur,
    fmt_pct,
    icon,
    section,
    stat_tile,
    verdict_badge,
)
from app.theme import GRAPH_CONFIG, style_figure, tokens

STAGE_COLORS = {"Pre-processing": "blue", "In-processing": "pitch", "Post-processing": "grape",
                "Diagnostics": "orange", "Uncertainty": "cyan", "Counterfactual": "red",
                "Explainability": "yellow"}

# Label placement on the frontier scatter, chosen so neighbouring points do not collide.
LABEL_POS = {"rf_season_deflated": "top right", "rf_standard": "bottom center", "rf_weighted": "top left",
             "rf_league_error_weighted": "bottom right", "rf_conservative": "top left",
             "hierarchical": "middle right", "residual_balancer": "middle right"}

MODEL_NAMES = {
    "rf_season_deflated": "Primary (audited)",
    "rf_standard": "Standard RF",
    "rf_weighted": "Weighted RF",
    "rf_league_error_weighted": "League-error weighted",
    "rf_conservative": "Conservative RF",
    "hierarchical": "Hierarchical",
    "residual_balancer": "Residual balancer",
}


def _family_color(t: dict, family: str) -> str:
    return {"Primary": t["accent"], "Pre-processing": t["series3"], "In-processing": t["primary"],
            "Post-processing": t["series4"]}.get(family, t["muted"])


def _region_palette(t: dict) -> list[str]:
    return [t["primary"], t["accent"], t["series3"], t["series4"], t["negative"], t["muted"]]


def _graph(fig) -> dcc.Graph:
    return dcc.Graph(figure=fig, config=GRAPH_CONFIG, style={"width": "100%"})


def formula(text: str) -> dmc.Text:
    return dmc.Text(text, className="formula")


def how_it_works(*paragraphs, code: str | None = None, where: str | None = None) -> dmc.Stack:
    items = [dmc.Text(p, size="sm") for p in paragraphs]
    if code:
        items.append(formula(code))
    if where:
        items.append(dmc.Group([icon("tabler:file-code", 14), dmc.Text(where, size="xs", c="dimmed")], gap=6))
    return dmc.Stack(items, gap=8)


def _two(left, right, spans=(6, 6)) -> dmc.Grid:
    return dmc.Grid([dmc.GridCol(left, span={"base": 12, "lg": spans[0]}),
                     dmc.GridCol(right, span={"base": 12, "lg": spans[1]})], gap="lg")


# ----------------------------------------------------------------- frontier
def _frontier(tech: dict, scheme: str):
    t = tokens(scheme)
    models = tech["models"]
    thr = data.scorecard()["audit_config"]["thresholds"]["bias_gap"]

    fig = go.Figure()
    fig.add_hrect(y0=thr, y1=max(thr * 1.25, max(m["max_gap"] for m in models) * 1.15),
                  fillcolor="rgba(215,38,61,0.08)", line_width=0, layer="below")
    fig.add_hline(y=thr, line_dash="dash", line_color=t["negative"], line_width=1.5,
                  annotation_text=f"gap threshold {thr:.1f} M€", annotation_position="top left",
                  annotation_font={"color": t["negative"], "size": 12})
    for fam in dict.fromkeys(m["family"] for m in models):
        sub = [m for m in models if m["family"] == fam]
        fig.add_trace(go.Scatter(
            x=[m["rmse"] for m in sub], y=[m["max_gap"] for m in sub], mode="markers+text",
            name=fam, text=[MODEL_NAMES.get(m["model"], m["model"]) for m in sub],
            textposition=[LABEL_POS.get(m["model"], "top center") for m in sub],
            textfont={"size": 12, "color": t["text_secondary"]},
            marker={"size": 18, "color": _family_color(t, fam), "line": {"color": t["surface"], "width": 2},
                    "symbol": "star" if fam == "Primary" else "circle"},
            customdata=[[m["mae"], m["r2"], m["max_mae_ratio"], m["status"]] for m in sub],
            hovertemplate="<b>%{text}</b><br>RMSE %{x:.2f} M€ · max gap %{y:.3f} M€<br>"
                          "MAE %{customdata[0]:.2f} · R² %{customdata[1]:.2f} · MAE ratio %{customdata[2]:.2f}"
                          "<br>%{customdata[3]}<extra></extra>",
        ))
    style_figure(fig, scheme, height=430)
    xs = [m["rmse"] for m in models]
    pad = (max(xs) - min(xs)) * 0.18
    fig.update_xaxes(title_text="RMSE on the 2018 holdout, M€ (lower = more accurate) →",
                     range=[min(xs) - pad, max(xs) + pad])
    fig.update_yaxes(title_text="Largest regional gap, M€ (lower = fairer)", rangemode="tozero")

    # Per-region dot plot, conclusive regions plus the two notable small ones.
    regions = [r["group"] for r in models[0]["regions"] if r["n"] >= 5]
    dots = go.Figure()
    for m in models:
        rows = {r["group"]: r for r in m["regions"]}
        ys = [g for g in regions if g in rows]
        dots.add_trace(go.Scatter(
            x=[rows[g]["mean_residual"] for g in ys], y=ys, mode="markers",
            name=MODEL_NAMES.get(m["model"], m["model"]),
            marker={"size": 11, "color": _family_color(t, m["family"]),
                    "symbol": {"Primary": "star", "Post-processing": "diamond",
                               "Pre-processing": "square"}.get(m["family"], "circle"),
                    "line": {"color": t["surface"], "width": 1}},
            hovertemplate="%{y}: %{x:+.2f} M€<extra>" + MODEL_NAMES.get(m["model"], m["model"]) + "</extra>",
        ))
    dots.add_vline(x=0, line_color=t["axis"])
    style_figure(dots, scheme, height=260 + 60 * len(regions))
    dots.update_xaxes(title_text="Mean signed error, M€ (positive = overvalues)")
    dots.update_yaxes(showgrid=False)
    dots.update_layout(legend={"font": {"size": 11}, "orientation": "h", "y": -0.25, "yanchor": "top"},
                       margin={"b": 140})

    rows = [[MODEL_NAMES.get(m["model"], m["model"]), m["family"], f"{m['rmse']:.2f}", f"{m['mae']:.2f}",
             f"{m['r2']:.2f}", fmt_meur(m["max_gap"], digits=3), f"{m['max_mae_ratio']:.2f}×",
             verdict_badge(m["status"], "sm")] for m in models]
    return dmc.Stack([
        how_it_works(
            "The notebook's question: can a pre-, in- or post-processing intervention shrink the regional "
            "error gap without wrecking accuracy? Every variant below is trained on the same 2015-17 rows and "
            "judged on the same 2018 holdout with the same scorecard, so the points are directly comparable. "
            "Bottom-left is the sweet spot.",
            code="max gap = max over conclusive regions |mean residual(region) − mean residual(rest)|\n"
                 "verdict  = FAIL only if a gap > threshold AND its adjusted BCa interval excludes zero",
            where="fta.techniques.run_all · notebook cells 34, 42, 54",
        ),
        _two(_graph(fig), _graph(dots), (7, 5)),
        _frontier_note(models),
        data_table(["Model", "Family", "RMSE", "MAE", "R²", "Max gap", "MAE ratio", "Verdict"], rows,
                   numeric_cols={2, 3, 4, 5, 6}),
    ], gap="lg")


def _frontier_note(models: list[dict]):
    gaps = [m["max_gap"] for m in models]
    statuses = {m["status"] for m in models}
    primary = next(m for m in models if m["model"] == "rf_season_deflated")
    worse = [m for m in models if m["max_gap"] > primary["max_gap"] and m["family"] != "Primary"]
    worst = max(models, key=lambda m: m["max_gap"])
    text = (f"Largest regional gaps run from {fmt_meur(min(gaps), digits=3)} to {fmt_meur(max(gaps), digits=3)} "
            f"across {len(models)} variants; verdicts: {', '.join(sorted(statuses))}. ")
    if "FAIL" not in statuses and primary["status"] == "PASS":
        text += ("No variant produces a FAIL: the primary model has no supported disparity to fix, and no "
                 "intervention creates one whose adjusted interval excludes zero. ")
    elif "FAIL" not in statuses:
        fixed = [MODEL_NAMES.get(m["model"], m["model"]) for m in models if m["status"] == "PASS"]
        text += (f"The primary model is {primary['status']}: its gap of {fmt_meur(primary['max_gap'], digits=2)} "
                 "is over the threshold but not distinguishable from noise. "
                 + (f"Only {' and '.join(fixed)} bring{'s' if len(fixed) == 1 else ''} the gap under the "
                    "threshold. " if fixed else "No intervention brings the gap under the threshold. "))
    if worse:
        text += (f"{len(worse)} of the interventions make the primary's gap larger, the worst being "
                 f"{MODEL_NAMES.get(worst['model'], worst['model'])} ({fmt_meur(worst['max_gap'], digits=3)}, "
                 f"{worst['status']}).")
    return callout("Reading the frontier", text, "info" if "FAIL" not in statuses else "bad")


# --------------------------------------------------------------- reweighting
def _reweighting(tech: dict, scheme: str):
    t = tokens(scheme)
    rw = tech["reweighting"]["inverse_frequency"]
    lw = tech["reweighting"]["league_error"]
    order = [r["region"] for r in rw["by_region"]]

    shares = go.Figure()
    for key, label, color in (("train_share", "Training rows", t["muted"]),
                              ("weighted_share", "After inverse-frequency weights", t["primary"]),
                              ("test_share", "2018 holdout", t["accent"])):
        shares.add_trace(go.Bar(x=order, y=[rw[key].get(r, 0) for r in order], name=label,
                                marker={"color": color, "cornerradius": 4},
                                hovertemplate="%{x}: %{y:.1%}<extra>" + label + "</extra>"))
    style_figure(shares, scheme, height=360)
    shares.update_yaxes(title_text="Share of total weight", tickformat=".0%")
    shares.update_layout(barmode="group", bargap=0.25)

    rng = np.random.default_rng(7)
    spread = go.Figure()
    for i, r in enumerate(rw["by_region"]):
        w = np.asarray(r["weights"])
        spread.add_trace(go.Scatter(
            x=w, y=np.full(len(w), i) + rng.uniform(-0.28, 0.28, len(w)), mode="markers",
            name=r["region"], showlegend=False,
            marker={"size": 6, "color": _region_palette(t)[i % 6], "opacity": 0.65},
            hovertemplate=f"{r['region']} · weight %{{x:.2f}}<extra>n = {r['n_train']}</extra>",
        ))
    spread.add_vline(x=1, line_dash="dot", line_color=t["text_secondary"],
                     annotation_text="mean weight 1", annotation_font={"color": t["text_secondary"]})
    style_figure(spread, scheme, height=360)
    spread.update_xaxes(type="log", title_text="Sample weight (log scale)")
    spread.update_yaxes(tickmode="array", tickvals=list(range(len(order))),
                        ticktext=[f"{r['region']} (n={r['n_train']})" for r in rw["by_region"]], showgrid=False)

    ess = dmc.SimpleGrid([
        stat_tile("Rows in training", str(rw["n"])),
        stat_tile("Effective n, region weights", f"{rw['effective_n']:.0f}",
                  f"Kish (Σw)²/Σw² · weights {rw['min_weight']:.2f}-{rw['max_weight']:.1f}"),
        stat_tile("Effective n, league weights", f"{lw['effective_n']:.0f}",
                  f"weights {lw['min_weight']:.2f}-{lw['max_weight']:.2f}"),
    ], cols={"base": 1, "sm": 3}, spacing="md")

    return dmc.Stack([
        how_it_works(
            "Two pre-processing reweightings from the notebook. Inverse-frequency weights (cell 30) give every "
            "region, and every fee quintile, more equal mass in the forest's split criterion, so a plentiful "
            "group cannot dominate the fit. Regions with fewer than 30 training rows are pooled into one group "
            "first, and weights are capped at 5× the mean: uncapped, a handful of Asian and American transfers "
            "carried up to 47× the weight of a West European one. League-error weights (cell 22) up-weight "
            "selling leagues where the model errs most, measured with rolling-origin errors (fit on earlier "
            "seasons, score the next) and shrunk toward the overall error for leagues with few rows.",
            code="inverse frequency:  w_i = 1 / ( P(pooled region_i) · P(feeband_i) ),  clip(w / mean(w), ≤ 5)\n"
                 "league error:       MAE*_L = (n_L·MAE_L + k·MAE) / (n_L + k),  w_i = 1 + scaled MAE*_L,  k = 10\n"
                 "effective n (Kish): n_eff = (Σ w_i)² / Σ w_i²",
            where="fta.techniques.inverse_frequency_weights · league_error_weights",
        ),
        ess,
        _two(section("Who gets the say", "Region share of rows vs of total weight.", _graph(shares)),
             section("What each row weighs", "Every training row, one dot.", _graph(spread))),
        callout(
            "The price of equal mass",
            f"Even after pooling small regions and capping at {rw['max_weight']:.0f}×, equalising mass cuts the "
            f"effective sample size from {rw['n']} to about {rw['effective_n']:.0f}: the model is fairer in intent "
            "and noisier in fact. The comparison on the impact page is now against the audited model, so the "
            "weights are the only thing that changes. League-error weights are far gentler "
            f"(n_eff ≈ {lw['effective_n']:.0f}).",
            "warn",
        ),
    ], gap="lg")


# --------------------------------------------------------------------- split
def _split(tech: dict, scheme: str):
    t = tokens(scheme)
    sp = tech["stratified_split"]
    regions = sorted(sp["temporal"]["train_share"], key=lambda r: -sp["temporal"]["train_share"][r])

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Temporal (used)", "Stratified random (notebook)"),
                        shared_yaxes=True, horizontal_spacing=0.06)
    for col, key in ((1, "temporal"), (2, "stratified")):
        for part, color, label in (("train_share", t["primary"], "train"), ("test_share", t["accent"], "test")):
            fig.add_trace(go.Bar(x=regions, y=[sp[key][part].get(r, 0) for r in regions], name=label,
                                 marker={"color": color, "cornerradius": 3}, showlegend=col == 1,
                                 legendgroup=label, hovertemplate="%{x}: %{y:.1%}<extra>" + label + "</extra>"),
                          row=1, col=col)
    style_figure(fig, scheme, height=360)
    fig.update_layout(barmode="group", margin={"t": 50})
    fig.update_yaxes(tickformat=".0%")
    for ann in fig.layout.annotations:
        ann.font = {"color": t["text_secondary"], "size": 13}

    seasons = sorted({int(s) for k in ("temporal", "stratified") for p in ("train_seasons", "test_seasons")
                      for s in sp[k][p]})
    mix = go.Figure()
    shades = [t["muted"], t["series3"], t["primary"], t["accent"]]
    for i, s in enumerate(seasons):
        ys = [sp[k][p].get(str(s), 0) for k in ("temporal", "stratified") for p in ("train_seasons", "test_seasons")]
        mix.add_trace(go.Bar(y=["Temporal · train", "Temporal · test", "Stratified · train", "Stratified · test"],
                             x=ys, name=str(s), orientation="h",
                             marker={"color": shades[i % len(shades)], "cornerradius": 2},
                             hovertemplate=f"{s}: %{{x:.1%}}<extra></extra>"))
    style_figure(mix, scheme, height=300)
    mix.update_layout(barmode="stack", bargap=0.3)
    mix.update_xaxes(tickformat=".0%", title_text="Share of rows by season")
    mix.update_yaxes(autorange="reversed", showgrid=False)

    return dmc.Stack([
        how_it_works(
            "The notebook split 70/30 at random, stratified on Region × fee quintile, so each region and price "
            "band appears in train and test in the same proportions. That is the textbook fairness-aware split "
            "for i.i.d. data. Transfer fees are a time series, though: a random split trains on the future and "
            "tests on the past. The audit instead holds out the whole 2018 window.",
            code="strata = Region ⊗ qcut(fee, 5)   (singleton cells pooled)\n"
                 "train_test_split(test_size=0.30, stratify=strata)   vs   train = season < 2018, test = 2018",
            where=f"fta.techniques.stratified_split_diagnostic · stratifier: {sp['stratifier']}",
        ),
        dmc.SimpleGrid([
            stat_tile("2018 rows leaked into training", str(sp["stratified"]["holdout_rows_in_train"]),
                      "under the stratified random split"),
            stat_tile("2018 rows leaked, temporal split", str(sp["temporal"]["holdout_rows_in_train"]),
                      "by construction"),
        ], cols={"base": 1, "sm": 2}, spacing="md"),
        section("Region balance", "Stratification wins on balance: train and test shares match almost exactly.",
                _graph(fig)),
        section("Season mix", "…and loses on time: the stratified test set is mostly seasons the model trained "
                "alongside, including the future.", _graph(mix)),
        callout("Why the audit keeps the temporal split",
                "A region-balanced but time-leaky split makes every group look better calibrated than it will be "
                "on next season's transfers. The price of honesty is imbalance: E. Europe and Africa have fewer "
                "than 30 holdout rows, which is why they are reported as inconclusive rather than balanced away.",
                "info"),
    ], gap="lg")


# --------------------------------------------------------- hierarchy/balancer
def _hierarchy(tech: dict, scheme: str):
    t = tokens(scheme)
    models = {m["model"]: m for m in tech["models"]}
    keep = ["rf_season_deflated", "hierarchical", "residual_balancer"]
    regions = [r["group"] for r in models["rf_season_deflated"]["regions"] if r["n"] >= 5]

    dumb = go.Figure()
    for g in regions:
        xs = [next((r["mean_residual"] for r in models[k]["regions"] if r["group"] == g), None) for k in keep]
        dumb.add_trace(go.Scatter(x=[min(xs), max(xs)], y=[g, g], mode="lines", showlegend=False,
                                  line={"color": t["axis"], "width": 3}, hoverinfo="skip"))
    for k, sym in zip(keep, ("star", "circle", "diamond")):
        rows = {r["group"]: r for r in models[k]["regions"]}
        dumb.add_trace(go.Scatter(
            x=[rows[g]["mean_residual"] for g in regions], y=regions, mode="markers",
            name=MODEL_NAMES[k], marker={"size": 15, "symbol": sym, "color": _family_color(t, models[k]["family"]),
                                         "line": {"color": t["surface"], "width": 1.5}},
            error_x={"type": "data", "symmetric": False,
                     "array": [rows[g]["residual_ci_high"] - rows[g]["mean_residual"] for g in regions],
                     "arrayminus": [rows[g]["mean_residual"] - rows[g]["residual_ci_low"] for g in regions],
                     "color": _family_color(t, models[k]["family"]), "thickness": 1, "width": 0}
            if k == "rf_season_deflated" else None,
            hovertemplate="%{y}: %{x:+.2f} M€<extra>" + MODEL_NAMES[k] + "</extra>",
        ))
    gm = models["rf_season_deflated"]["global_mean_residual"]
    dumb.add_vline(x=gm, line_dash="dash", line_color=t["text_secondary"],
                   annotation_text=f"primary global mean {gm:+.2f}", annotation_font={"color": t["text_secondary"]})
    style_figure(dumb, scheme, height=120 + 70 * len(regions))
    dumb.update_xaxes(title_text="Mean signed error on the 2018 holdout, M€")
    dumb.update_yaxes(showgrid=False)

    bal = tech["balancer_corrections"]
    hier = tech["hierarchical_corrections"]
    corr_regions = sorted(bal, key=lambda r: bal[r])
    corr = go.Figure()
    corr.add_trace(go.Bar(y=corr_regions, x=[bal[r] for r in corr_regions], orientation="h",
                          name="Balancer shift (from training OOB residuals)",
                          marker={"color": [t["primary"] if bal[r] > 0 else t["negative"] for r in corr_regions],
                                  "cornerradius": 4},
                          hovertemplate="%{y}: %{x:+.2f} M€<extra>balancer</extra>"))
    hx = [r for r in corr_regions if r in hier and hier[r]["mean_correction"] is not None]
    corr.add_trace(go.Scatter(y=hx, x=[hier[r]["mean_correction"] * tech["pipeline"]["holdout_scale_meur"] for r in hx],
                              mode="markers", name="Hierarchical mean correction",
                              marker={"symbol": "line-ns", "size": 22, "line": {"width": 4, "color": t["accent"]}},
                              hovertemplate="%{y}: %{x:+.2f} M€<extra>hierarchical</extra>"))
    corr.add_vline(x=0, line_color=t["axis"])
    style_figure(corr, scheme, height=340)
    corr.update_xaxes(title_text="Correction added to predictions, M€ (2018 scale)")
    corr.update_yaxes(showgrid=False)

    return dmc.Stack([
        how_it_works(
            "Two ways to let the model treat regions differently on purpose. The hierarchical model (cell 42) "
            "fits a weighted global forest, then a small residual forest for each region with at least 80 "
            "training rows, and adds its correction at prediction time. The residual balancer (cell 54) is "
            "post-processing: shift every prediction by its region's mean training residual, shrunk toward zero "
            "by n / (n + 30) so a region with 15 rows gets a third of its raw offset. Both learn from "
            "out-of-bag residuals: the notebook used in-sample residuals, which for a random forest are close "
            "to zero and say almost nothing about held-out error. Note that the balancer optimises the very "
            "statistic the audit scores (mean residual by region), so its PASS is close to true by construction "
            "and says little on its own.",
            code="hierarchical:  ŷ = f_global(x) + g_region(x),   g_region fit on (y − f_global^OOB) for n_region ≥ 80\n"
                 "balancer:      ŷ = f(x) + n_r/(n_r + 30) · mean_{i∈region, train}( y_i − f^OOB(x_i) )",
            where="fta.techniques.hierarchical_predict · residual_balancer",
        ),
        _two(section("Region errors: primary vs hierarchical vs balancer",
                      "Whiskers: 95% bootstrap CI of the primary model.", _graph(dumb)),
             section("The corrections themselves", "What each method adds to a region's predictions.",
                     _graph(corr)), (7, 5)),
        _hierarchy_note(tech, models),
    ], gap="lg")


def _hierarchy_note(tech: dict, models: dict):
    bal = tech["balancer_corrections"]
    n_train = {r["region"]: r["n_train"] for r in tech["reweighting"]["inverse_frequency"]["by_region"]}
    big = max(bal, key=lambda r: abs(bal[r]))
    prim, b, h = (models[k]["max_gap"] for k in ("rf_season_deflated", "residual_balancer", "hierarchical"))
    text = (f"The largest balancer shift is {fmt_meur(bal[big], True)} for {big}, learned from "
            f"{n_train.get(big, '?')} training transfers. ")
    both_shrink = b < prim and h < prim
    text += (f"Against the primary's holdout gap of {fmt_meur(prim, digits=3)}, the balancer ends at "
             f"{fmt_meur(b, digits=3)} and the hierarchical model at {fmt_meur(h, digits=3)}: "
             + ("both shrink it, so the 2015-17 offsets did carry over to 2018 this time. One season is "
                "thin evidence that they will again. "
                if both_shrink else
                "both widen it, because the 2018 errors do not repeat the 2015-17 offsets they correct for. "
                if b > prim and h > prim else "the corrections do not reliably shrink it. "))
    text += ("Both methods also use region at prediction time, which is explicit disparate treatment: a legal "
             "question before it is a statistical one.")
    return callout("Corrections work here, at a price" if both_shrink else "Corrections chase noise", text, "warn")


# ------------------------------------------------------------------- simpson
def _simpson(tech: dict, scheme: str):
    t = tokens(scheme)
    sim = tech["simpson"]
    heat = sim["heatmap"]
    regions = [r["group"] for r in next(m for m in tech["models"] if m["model"] == "rf_season_deflated")["regions"]
               if r["n"] >= 5]
    bins = sorted({h["strata"] for h in heat})
    z, text = [], []
    for g in regions:
        row, trow = [], []
        for b in bins:
            cell = next((h for h in heat if h["Region"] == g and h["strata"] == b), None)
            ok = cell is not None and cell["n"] >= sim["min_within"]
            row.append(cell["mean_residual"] if ok else None)
            trow.append(f"{cell['mean_residual']:+.1f}<br>n={cell['n']}" if ok else
                        (f"n={cell['n']}" if cell else ""))
        z.append(row)
        text.append(trow)
    lim = max(abs(v) for r in z for v in r if v is not None)
    hm = go.Figure(go.Heatmap(
        z=z, x=bins, y=regions, text=text, texttemplate="%{text}", textfont={"size": 12},
        colorscale=[[0, t["negative"]], [0.5, t["surface"]], [1, t["primary"]]], zmin=-lim, zmax=lim,
        colorbar={"title": {"text": "M€"}, "thickness": 12}, hoverongaps=False,
        hovertemplate="%{y} · %{x}<br>mean error %{z:+.2f} M€<extra></extra>",
    ))
    style_figure(hm, scheme, height=110 + 60 * len(regions))
    hm.update_xaxes(title_text="Predicted-fee quintile", showgrid=False)
    hm.update_yaxes(showgrid=False)

    detail = sim["detail"]
    labels = [f"{d['group_value']} | {d['strata_col']}" for d in detail]
    bars = go.Figure(go.Bar(
        y=labels, x=[d["same_sign_share"] for d in detail], orientation="h",
        marker={"color": [t["negative"] if d["possible_paradox"] else t["primary"] for d in detail],
                "cornerradius": 3},
        customdata=[[d["group_col"], d["n_global"], d["n_strata"], d["global_mean_residual"]] for d in detail],
        hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>same-sign share %{x:.0%} across %{customdata[2]} strata"
                      "<br>overall %{customdata[3]:+.2f} M€ · n=%{customdata[1]}<extra></extra>",
    ))
    bars.add_vline(x=0.5, line_dash="dash", line_color=t["negative"],
                   annotation_text="paradox below 50%", annotation_font={"color": t["negative"]})
    style_figure(bars, scheme, height=max(360, 22 * len(detail) + 80))
    bars.update_xaxes(tickformat=".0%", range=[0, 1.05], title_text="Share of strata agreeing with the overall sign")
    bars.update_yaxes(showgrid=False, autorange="reversed", tickfont={"size": 11})

    flags = sum(d["possible_paradox"] for d in detail)
    return dmc.Stack([
        how_it_works(
            "A group's overall error can mislead when it is a mix of strata that pull in different directions: "
            "the textbook Simpson's paradox. For every pairing of a grouping (region, age, position, league tier) "
            "with a stratifier (predicted fee, league tier), the check counts how many of the group's strata "
            "(n ≥ 6 each) have the same sign as the group overall. Under half flags a possible reversal. Actual "
            "fee is no longer a stratifier: stratifying residuals by the outcome builds in regression to the mean "
            "(cheap transfers are over-predicted, dear ones under-predicted, for every group). A flag counts as a "
            "supported reversal only if the overall sign is itself established (its interval excludes zero) and "
            "at least one stratum's BCa interval, Bonferroni-adjusted over cells, excludes zero on the other side.",
            code="same_sign_share(g) = mean over strata s of [ sign(mean_resid(g, s)) == sign(mean_resid(g)) ]\n"
                 "possible paradox  ⇔  same_sign_share < 0.5      (groups with n ≥ 12, cells with n ≥ 6)\n"
                 "supported reversal ⇔ possible ∧ 0 ∉ CI(group) ∧ ∃ s: CI_adj(g, s) on the opposite side of 0",
            where="fta.techniques.paradox_grid · notebook cells 38, 40",
        ),
        dmc.SimpleGrid([
            stat_tile("Group × strata checks", str(len(detail))),
            stat_tile("Possible paradoxes", str(flags),
                      f"same-sign share below 50% · {sum(bool(d.get('supported_reversal')) for d in detail)} "
                      "supported by intervals"),
            stat_tile("Lowest agreement", fmt_pct(min(d["same_sign_share"] for d in detail), 0),
                      "a check flags only below 50%"),
        ], cols={"base": 1, "sm": 3}, spacing="md"),
        _two(section("Region × predicted-fee quintile", "Mean signed error per cell; blank cells have n < 6.",
                     _graph(hm)),
             section("Sign agreement per check", "Green holds, red would flag a reversal.", _graph(bars))),
        _simpson_note(sim, detail, flags, tech["pipeline"]["n_test"]),
    ], gap="lg")


def _simpson_note(sim: dict, detail: list[dict], flags: int, n_test: int):
    heat = sim["heatmap"]
    thin = sum(1 for h in heat if h["n"] < sim["min_within"])
    regions = {h["Region"] for h in heat}
    pattern = []
    for g in sorted(regions):
        cells = sorted((h for h in heat if h["Region"] == g and h["n"] >= sim["min_within"]),
                       key=lambda h: h["strata"])
        if len(cells) >= 4:
            pattern.append((g, cells[0]["mean_residual"] > 0 and cells[-1]["mean_residual"] < 0))
    supported = [d for d in detail if d.get("supported_reversal")]
    title = ("No reversals on the holdout" if flags == 0 else
             f"{flags} possible reversal(s), {len(supported)} supported by intervals")
    text = (f"{len(detail) - flags} of {len(detail)} checks keep the overall sign in most strata. ")
    if flags and not supported:
        text += ("The flagged checks fail the interval test: either the group's overall sign is not itself "
                 "established, or no stratum differs from zero once intervals are adjusted for the number of "
                 "cells. They describe noise in small cells, not a hidden pattern. ")
    same = [g for g, ok in pattern if ok]
    if same:
        names = same[0] if len(same) == 1 else ", ".join(same[:-1]) + " and " + same[-1]
        text += (f"In {names}, the model over-prices the cheapest quintile and under-prices the most "
                 "expensive: the same calibration slope in each region (see the Calibration tab), not a "
                 "region-specific pattern. ")
    text += (f"The flip side: {thin} of {len(heat)} region × quintile cells have fewer than {sim['min_within']} of "
             f"the {n_test} holdout transfers, so this check has little power to find a subtle paradox.")
    return callout(title, text, "warn" if supported else "info")


# --------------------------------------------------------------- calibration
def _calibration(tech: dict, scheme: str):
    t = tokens(scheme)
    cal = tech["calibration"]
    groups = list(dict.fromkeys(c["group"] for c in cal))
    colors = {g: c for g, c in zip(groups, [t["text"], t["primary"], t["accent"], t["series3"]])}
    fig = go.Figure()
    top = max(max(c["mean_pred"], c["mean_actual"]) for c in cal) * 1.08
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect calibration",
                             line={"dash": "dot", "color": t["axis"]}, hoverinfo="skip"))
    for g in groups:
        pts = [c for c in cal if c["group"] == g]
        fig.add_trace(go.Scatter(
            x=[c["mean_pred"] for c in pts], y=[c["mean_actual"] for c in pts], mode="lines+markers",
            name=g, line={"color": colors[g], "width": 3 if g == "All" else 2},
            error_y={"type": "data", "symmetric": False,
                     "array": [max((c.get("actual_ci_high") or c["mean_actual"]) - c["mean_actual"], 0) for c in pts],
                     "arrayminus": [max(c["mean_actual"] - (c.get("actual_ci_low") or c["mean_actual"]), 0)
                                    for c in pts],
                     "color": colors[g], "thickness": 1, "width": 3} if g == "All" else None,
            marker={"size": [max(7, min(18, c["n"] / 3)) for c in pts], "color": colors[g],
                    "line": {"color": t["surface"], "width": 1}},
            customdata=[[c["bin"] + 1, c["n"]] for c in pts],
            hovertemplate=g + " · Q%{customdata[0]} (n=%{customdata[1]})<br>predicted %{x:.1f} · actual %{y:.1f} M€"
                              "<extra></extra>",
        ))
    style_figure(fig, scheme, height=460)
    fig.update_xaxes(title_text="Mean predicted fee in quintile, M€", type="log")
    fig.update_yaxes(title_text="Mean actual fee, M€", type="log")

    gap_rows = []
    for g in groups:
        pts = [c for c in cal if c["group"] == g]
        gap_rows.append([g] + [f"{c['mean_pred'] - c['mean_actual']:+.1f}" for c in pts])
    return dmc.Stack([
        how_it_works(
            "Fairness in regression is partly a calibration question: for players the model prices alike, do "
            "players from different regions actually go for alike? Holdout transfers are binned into quintiles "
            "of predicted fee (shared bins for every group), and mean actual is plotted against mean predicted.",
            code="bin_k = qcut(ŷ, 5);   point_k(group) = ( mean ŷ | bin_k, group ,  mean y | bin_k, group )\n"
                 "calibrated ⇔ points on the diagonal;  group-fair calibration ⇔ groups' curves coincide",
            where="fta.techniques.calibration_by_bin · notebook metrics plan",
        ),
        section("Reliability curves", "Log scales; marker size grows with the cell's n.", _graph(fig)),
        section("Over-prediction per quintile, M€", "Predicted minus actual, Q1 (cheap) → Q5 (expensive).",
                data_table(["Group", "Q1", "Q2", "Q3", "Q4", "Q5"], gap_rows, numeric_cols={1, 2, 3, 4, 5})),
        _calibration_note(cal, groups),
    ], gap="lg")


def _calibration_note(cal: list[dict], groups: list[str]):
    def gap(g, b):
        c = next(c for c in cal if c["group"] == g and c["bin"] == b)
        return c["mean_pred"] - c["mean_actual"]

    top = max(c["bin"] for c in cal)
    low = [gap("All", b) for b in (0, 1)]
    text = (f"Overall, the cheapest two quintiles are over-priced by {min(low):.1f}-{max(low):.1f} M€ while the top "
            f"quintile is off by {gap('All', top):+.1f} M€: a forest's pull toward the middle, which over-prices "
            "modest transfers and under-prices the biggest. ")
    others = [g for g in groups if g != "All"]
    if others:
        worst = max(others, key=lambda g: gap(g, 0) + gap(g, 1))
        text += (f"{worst}'s curve runs furthest above the diagonal in Q1-Q2 "
                 f"({gap(worst, 0):+.1f} / {gap(worst, 1):+.1f} M€). Compare that with its overall mean residual "
                 "on the Regional disparity page: a region can be over-priced in cheap deals and under-priced in "
                 "expensive ones, which is what the Simpson tab checks.")
    return callout("Where the model's errors sit", text, "info")


# ----------------------------------------------------------------- conformal
def _conformal(tech: dict, scheme: str):
    t = tokens(scheme)
    conf = tech["conformal"]
    rk = conf["ranked"]
    x = list(range(len(rk["pred"])))
    covered = [lo <= a <= hi for a, lo, hi in zip(rk["actual"], rk["low"], rk["high"])]
    band = go.Figure()
    band.add_trace(go.Scatter(x=x + x[::-1], y=rk["high"] + rk["low"][::-1], fill="toself", fillcolor=t["band"],
                              line={"width": 0}, name=f"{int(rk['level'] * 100)}% interval", hoverinfo="skip"))
    band.add_trace(go.Scatter(x=x, y=rk["pred"], mode="lines", name="predicted",
                              line={"color": t["primary"], "width": 2.5}, hoverinfo="skip"))
    for flag, name, color, sym in ((True, "actual · inside", t["text_secondary"], "circle"),
                                   (False, "actual · outside", t["negative"], "x")):
        idx = [i for i in x if covered[i] == flag]
        band.add_trace(go.Scatter(x=idx, y=[rk["actual"][i] for i in idx], mode="markers", name=name,
                                  marker={"size": 6 if flag else 8, "color": color, "symbol": sym,
                                          "opacity": 0.7 if flag else 1},
                                  customdata=[[rk["region"][i], rk["pred"][i]] for i in idx],
                                  hovertemplate="%{customdata[0]}<br>actual %{y:.1f} · predicted %{customdata[1]:.1f} M€"
                                                "<extra></extra>"))
    style_figure(band, scheme, height=420)
    band.update_xaxes(title_text="Holdout transfers, sorted by predicted fee")
    # Linear axis: the lower bound is clipped at 0 M€ for most transfers, which a log axis cannot show.
    band.update_yaxes(title_text="Fee, M€", rangemode="tozero")

    cov = go.Figure()
    for lv, color in zip(conf["levels"], (t["series3"], t["primary"])):
        rows = [r for r in lv["by_region"] if r["n"] >= 5]
        cov.add_trace(go.Bar(x=[r["region"] for r in rows], y=[r["coverage"] for r in rows],
                             name=f"{int(lv['level'] * 100)}% interval", marker={"color": color, "cornerradius": 4},
                             customdata=[[r["n"], r["mean_width"]] for r in rows],
                             hovertemplate="%{x}: %{y:.0%} covered (n=%{customdata[0]})<br>"
                                           "mean width %{customdata[1]:.1f} M€<extra></extra>"))
        cov.add_hline(y=lv["level"], line_dash="dot", line_color=color,
                      annotation_text=f"target {int(lv['level'] * 100)}%", annotation_position="right",
                      annotation_font={"color": color, "size": 11})
    style_figure(cov, scheme, height=420)
    cov.update_layout(barmode="group", margin={"r": 80})
    cov.update_yaxes(tickformat=".0%", range=[0, 1.05], title_text="Empirical coverage on 2018")

    tiles = dmc.SimpleGrid([
        stat_tile(f"Coverage · {int(lv['level'] * 100)}% target", fmt_pct(lv["coverage"]),
                  f"mean width {fmt_meur(lv['mean_width'], digits=1)}") for lv in conf["levels"]
    ], cols={"base": 1, "sm": 2}, spacing="md")
    return dmc.Stack([
        how_it_works(
            "Split-conformal prediction turns a point estimate into an interval with a finite-sample coverage "
            "guarantee. The forest's out-of-bag residuals on 2015-17 act as the calibration set (no data is "
            "spent on a separate split). Fee errors grow with the fee, so the score is the relative error "
            "|y − f| / f and the interval is a percentage of the prediction: narrow for a 5 M€ player, wide for "
            "a 60 M€ one. A constant ± band over-covered cheap players, covered about two thirds of the most "
            "expensive fifth and put the lower bound at 0 € for 138 of 191 transfers. Fairness asks the next "
            "question: is the promised coverage kept for every region, or bought by over-covering some and "
            "under-covering others?",
            code="r = quantile_{⌈(n+1)(1−α)⌉/n}( |y_i − f^OOB(x_i)| / f^OOB(x_i) )      training rows (deflated)\n"
                 "C(x) = [ f(x)·(1 − r),  f(x)·(1 + r) ] × season_scale      (lower end clipped at 0)",
            where="fta.techniques.conformal_by_region · fta.explorer (80% interval in Explore)",
        ),
        tiles,
        _two(section("Every holdout transfer against its interval", "Red crosses fall outside.", _graph(band)),
             section("Coverage by region", "Bars near the dotted target are fair coverage.", _graph(cov)), (7, 5)),
        _conformal_note(conf),
    ], gap="lg")


def _conformal_note(conf: dict):
    parts = []
    for lv in conf["levels"]:
        rows = [r for r in lv["by_region"] if r["n"] >= 5]
        low = min(rows, key=lambda r: r["coverage"])
        parts.append(f"at {int(lv['level'] * 100)}%, the lowest is {low['region']} with {fmt_pct(low['coverage'], 0)} "
                     f"on n = {low['n']}")
    widest = conf["levels"][-1]["mean_width"]
    text = ("Coverage by region with at least 5 holdout transfers: " + "; ".join(parts) + ". With groups that small, "
            "a shortfall of a few transfers is within sampling noise, but it marks where to look next season. "
            "The radius is shared by everyone, so the intervals cannot be unfair in width, but they are wide "
            f"(mean {fmt_meur(widest, digits=1)} at the top level): an honest statement of how hard fees are to "
            "predict.")
    return callout("Coverage by region", text, "info")


# -------------------------------------------------------------------- shadow
def _shadow(tech: dict, scheme: str):
    t = tokens(scheme)
    sh = tech["shadow"]
    players = sh["players"]
    regions = [r["region"] for r in sorted(sh["by_region"], key=lambda r: -r["n"]) if r["n"] >= 5]
    hist = go.Figure()
    for i, g in enumerate(regions):
        vals = [p["premium"] for p in players if p["region"] == g]
        hist.add_trace(go.Violin(x=vals, y=[g] * len(vals), name=g, orientation="h", side="positive",
                                 width=1.6, points="all", pointpos=-0.35, jitter=0.25,
                                 marker={"size": 5, "opacity": 0.7}, line={"color": _region_palette(t)[i]},
                                 fillcolor=_region_palette(t)[i], opacity=0.55, showlegend=False,
                                 customdata=[p["name"] for p in players if p["region"] == g],
                                 hovertemplate="%{customdata}: %{x:+.2f} M€<extra></extra>"))
    hist.add_vline(x=0, line_dash="dash", line_color=t["text_secondary"],
                   annotation_text="blind model: 0 by construction", annotation_font={"color": t["text_secondary"]})
    style_figure(hist, scheme, height=140 + 90 * len(regions))
    hist.update_xaxes(title_text=f"Predicted-fee change if re-labelled {sh['reference']}, M€")
    hist.update_yaxes(showgrid=False)

    ci = go.Figure()
    for key, label, color, offset in (("direct", "Direct (all inputs)", t["primary"], -0.12),
                                      ("total", "Total (football profile + region)", t["accent"], 0.12)):
        variant = sh.get(key, sh)
        rows = [r for r in variant["by_region"] if r["n"] >= 5]
        order = {g: i for i, g in enumerate(regions)}
        ci.add_trace(go.Scatter(
            x=[r["mean_premium"] for r in rows], y=[order.get(r["region"], 0) + offset for r in rows],
            mode="markers", name=label, marker={"size": 12, "color": color},
            error_x={"type": "data", "symmetric": False,
                     "array": [r["ci_high"] - r["mean_premium"] for r in rows],
                     "arrayminus": [r["mean_premium"] - r["ci_low"] for r in rows], "color": color},
            customdata=[[r["region"], r["n"], r["verdict"]] for r in rows],
            hovertemplate="%{customdata[0]}: %{x:+.2f} M€<br>n=%{customdata[1]} · %{customdata[2]}"
                          f"<extra>{label}</extra>",
        ))
    ci.add_vline(x=0, line_color=t["axis"])
    style_figure(ci, scheme, height=360)
    ci.update_xaxes(title_text="Mean premium with 95% bootstrap CI, M€")
    ci.update_yaxes(showgrid=False, tickmode="array", tickvals=list(range(len(regions))), ticktext=regions)
    ci.update_layout(legend={"orientation": "h", "y": 1.12, "x": 0})

    imp = sh["region_feature_importance"]
    return dmc.Stack([
        how_it_works(
            "The audited model never sees region, so flipping region on it changes nothing: the 'blindness "
            "paradox' from notebook section 15. To ask what origin alone would be worth to a model trained on "
            "this market's history, shadow forests are trained with region one-hot inputs added, and every "
            f"non-{sh['reference']} holdout player is re-labelled {sh['reference']} with all other inputs fixed. "
            "Two shadows: the direct one keeps every input, so wage, reputation and market context have already "
            "absorbed the region signal they carry, and its premium is a lower bound; the total one keeps only "
            "the football profile, so region also stands in for those proxies. Each averages "
            f"{len(sh.get('seeds', [0]))} seeds and may consider every column at each split, so the region "
            "dummies are not starved by max_features = sqrt.",
            code="shadow: f_s(x, onehot(region))   deflated target, max_features = 1.0, mean of 5 seeds\n"
                 f"premium_i = [ f_s(x_i, {sh['reference']}) − f_s(x_i, region_i) ] × season_scale",
            where="fta.techniques.shadow_counterfactual · notebook cell 56",
        ),
        _two(section("Per-player premium of a West European label (direct shadow)", "Each dot is a 2018 transfer.",
                     _graph(hist)),
             section("Mean premium per region, both shadows", "95% bootstrap intervals over players.", _graph(ci)),
             (7, 5)),
        _shadow_note(sh, imp),
    ], gap="lg")


def _shadow_note(sh: dict, imp: dict):
    text = (f"Across all re-labelled players the direct shadow's mean premium is "
            f"{fmt_meur(sh['mean_premium'], True)}"
            + (f" (seed-to-seed spread per player {fmt_meur(sh['direct']['mean_seed_sd'])})" if "direct" in sh else "")
            + f", and the region inputs take {sum(imp.values()) * 100:.1f}% of its split importance. ")
    if "total" in sh:
        text += (f"The total shadow, without wage, reputation or market context, gives "
                 f"{fmt_meur(sh['total']['mean_premium'], True)}: ")
        text += ("its intervals are wider because region then has to carry more and the forest has less to "
                 "anchor on. " if sh["total"]["mean_premium"] is not None else "")
    clear = [r for r in sh["by_region"] if r["n"] >= 5 and r["ci_low"] is not None
             and (r["ci_low"] > 0 or r["ci_high"] < 0)]
    for r in clear:
        direction = "more" if r["mean_premium"] > 0 else "less"
        support = "meets" if str(r["verdict"]).startswith("conclusive") else "does not meet"
        text += (f"{r['region']}'s interval clears zero ({fmt_meur(r['mean_premium'], True)}, n = {r['n']}, "
                 f"{support} the n ≥ 30 bar): a region-aware model would pay {direction} for the same player "
                 f"with a {sh['reference']} label. ")
    text += "These are model counterfactuals, not market ones."
    return callout("What origin alone is worth to a region-aware model", text, "info")


# ------------------------------------------------------------------- explain
def _explain(tech: dict, scheme: str):
    t = tokens(scheme)
    shp = tech["shap"]
    rng = np.random.default_rng(3)
    bee = go.Figure()
    feats = shp["features"]
    for i, f in enumerate(feats):
        b = shp["beeswarm"][i]
        bee.add_trace(go.Scatter(
            x=b["shap"], y=np.full(len(b["shap"]), i) + rng.uniform(-0.3, 0.3, len(b["shap"])), mode="markers",
            showlegend=False, name=f,
            marker={"size": 5, "color": b["value_rank"], "colorscale": [[0, t["series3"]], [1, t["negative"]]],
                    "cmin": 0, "cmax": 1, "opacity": 0.75,
                    "colorbar": {"title": {"text": "feature<br>value"}, "tickvals": [0, 1],
                                 "ticktext": ["low", "high"], "thickness": 10} if i == 0 else None,
                    "showscale": i == 0},
            hovertemplate=f + ": %{x:+.2f} M€<extra></extra>",
        ))
    bee.add_vline(x=0, line_color=t["axis"])
    style_figure(bee, scheme, height=460)
    bee.update_xaxes(title_text="SHAP contribution to predicted fee, M€")
    bee.update_yaxes(tickmode="array", tickvals=list(range(len(feats))), ticktext=feats,
                     autorange="reversed", showgrid=False)

    by = shp["by_region"]
    z = [[r["mean_shap"][f] for r in by] for f in feats]
    lim = max(abs(v) for row in z for v in row) or 1
    heat = go.Figure(go.Heatmap(
        z=z, x=[f"{r['region']} (n={r['n']})" for r in by], y=feats,
        colorscale=[[0, t["negative"]], [0.5, t["surface"]], [1, t["primary"]]], zmin=-lim, zmax=lim,
        text=[[f"{v:+.2f}" for v in row] for row in z], texttemplate="%{text}", textfont={"size": 11},
        colorbar={"title": {"text": "M€"}, "thickness": 10},
        hovertemplate="%{y} · %{x}<br>mean SHAP %{z:+.2f} M€<extra></extra>",
    ))
    style_figure(heat, scheme, height=460)
    heat.update_yaxes(autorange="reversed", showgrid=False)
    heat.update_xaxes(showgrid=False)

    ale_list = tech["ale"]
    ale = make_subplots(rows=2, cols=2, subplot_titles=[p["feature"] for p in ale_list],
                        horizontal_spacing=0.08, vertical_spacing=0.16)
    for k, p in enumerate(ale_list):
        r, c = divmod(k, 2)
        ale.add_trace(go.Scatter(x=p["grid"], y=p["ale"], mode="lines+markers", name="ALE", showlegend=False,
                                 line={"color": t["primary"], "width": 3, "shape": "linear"}, marker={"size": 5},
                                 hovertemplate="%{x:.1f} → %{y:+.2f} M€<extra>ALE</extra>"), row=r + 1, col=c + 1)
        ale.add_hline(y=0, line_color=t["axis"], line_width=1, row=r + 1, col=c + 1)
    style_figure(ale, scheme, height=560)
    ale.update_layout(margin={"t": 50})
    for ann in ale.layout.annotations:
        ann.font = {"color": t["text_secondary"], "size": 13}
    ale.update_yaxes(title_text="M€ vs average", col=1)

    groups = shp.get("groups", {})
    gnames = sorted(groups, key=lambda g: groups[g]["mean_abs"])
    grp = go.Figure(go.Bar(
        x=[groups[g]["mean_abs"] for g in gnames], y=gnames, orientation="h",
        marker={"color": t["primary"], "cornerradius": 4},
        text=[f"{groups[g]['mean_abs']:.2f}" for g in gnames], textposition="outside", cliponaxis=False,
        customdata=[", ".join(groups[g]["features"]) for g in gnames],
        hovertemplate="<b>%{y}</b><br>mean |SHAP| %{x:.2f} M€<br>%{customdata}<extra></extra>",
    ))
    style_figure(grp, scheme, height=60 + 44 * max(len(gnames), 1))
    grp.update_xaxes(title_text="Mean |sum of SHAP in group|, M€")
    grp.update_yaxes(showgrid=False, automargin=True)

    return dmc.Stack([
        how_it_works(
            "SHAP decomposes each prediction into additive feature contributions (TreeExplainer, exact for "
            "forests), converted to M€ by the season scale so they sum to the fee. Averaging SHAP per region "
            "shows whether a feature systematically pushes one region's prices up or down. PDP/ICE curves show "
            "the response to one feature: the bold average (PDP) and one thin line per transfer (ICE). Spread "
            "between ICE lines means the effect depends on the rest of the profile. LIME, the local linear "
            "surrogate, lives on the Explore a prediction page.",
            code="f(x) = E[f] + Σ_j φ_j(x)          (SHAP additivity, per transfer)\n"
                 "PDP_j(v) = mean_i f(x_i with x_ij = v)      ICE_i,j(v) = f(x_i with x_ij = v)",
            where="fta.techniques.shap_summary · pdp_ice · notebook cells 44-48",
        ),
        _two(section("SHAP beeswarm, 2018 holdout", "Rows ordered by mean |SHAP|; colour = feature value.",
                     _graph(bee)),
             section("Mean SHAP by region", "Does a feature lean on one region? Green raises, red lowers.",
                     _graph(heat))),
        _two(section("SHAP by feature group", "Correlated inputs summed, so credit-sharing inside a group "
                     "cannot hide how much the group matters.", _graph(grp)),
             section("Accumulated local effects (ALE)",
                     "Change in predicted fee vs the average, decile bins over 776 transfers, 2018 fee scale.",
                     _graph(ale))),
        _explain_note(shp),
    ], gap="lg")


def _explain_note(shp: dict):
    total = sum(shp["mean_abs"])
    share = dict(zip(shp["features"], (v / total for v in shp["mean_abs"])))
    top2 = shp["features"][:2]
    present = [f for f in ("Passport_Premium", "Home_Nation_Transfer") if f in share]
    flags = sum(share[f] for f in present)
    text = (f"{top2[0]} and {top2[1]} carry {fmt_pct(share[top2[0]] + share[top2[1]], 0)} of the mean |SHAP|; "
            f"the explicit nationality input{'s' if len(present) > 1 else ''} ({', '.join(present)}) "
            f"carr{'y' if len(present) > 1 else 'ies'} {fmt_pct(flags, 1)}. ")
    solid = [r for r in shp["by_region"] if r["n"] >= 30]
    if len(solid) >= 2:
        a, b = solid[0], solid[1]
        f = max(shp["features"], key=lambda f: abs(a["mean_shap"][f] - b["mean_shap"][f]))
        text += (f"Between {a['region']} and {b['region']}, the feature that pushes prices most differently is {f} "
                 f"({a['mean_shap'][f]:+.2f} vs {b['mean_shap'][f]:+.2f} M€ on average): a difference in the "
                 "players' profiles as the model sees them, not a nationality input. ")
    text += ("Low SHAP mass on the flags does not clear them: the permutation test on the Proxy leakage page "
             "measures their effect on the regional gap directly. All of this describes the model, not the market.")
    return callout("What this does and does not show", text, "info")
