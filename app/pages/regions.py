"""Per-region residuals on the held-out season, with bootstrap intervals."""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import Input, Output, callback

from app import data
from app.components import (
    callout,
    data_table,
    fmt_meur,
    graph,
    page_header,
    section,
    support_badge,
)
from app.theme import style_figure, tokens

dash.register_page(__name__, path="/regions", name="Regional disparity", order=2, section="Audit",
                   icon="tabler:world", nav_hint="Errors by origin region")

METRICS = {
    "residual": {
        "label": "Signed error",
        "col": "mean_residual", "lo": "residual_ci_low", "hi": "residual_ci_high",
        "axis": "Mean signed error, M€ (positive = model overvalues)",
    },
    "mae": {
        "label": "Absolute error",
        "col": "MAE", "lo": "mae_ci_low", "hi": "mae_ci_high",
        "axis": "Mean absolute error, M€",
    },
}


def _reportable(stats: dict) -> list[dict]:
    return [r for r in stats["regions"] if not str(r["verdict"]).startswith("not reported")]


def layout(**_):
    try:
        stats = data.region_stats()
        card = data.scorecard()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    regions = _reportable(stats)
    hidden = [r for r in stats["regions"] if r not in regions]
    level = int(stats["confidence_level"] * 100)

    controls = dmc.SegmentedControl(
        id="region-metric",
        value="residual",
        data=[{"value": k, "label": v["label"]} for k, v in METRICS.items()],
        radius="md",
        mb="sm",
        style={"maxWidth": 420},
        fullWidth=True,
    )

    chart = section(
        f"Error by origin region · {stats['holdout_season']} holdout",
        f"Dots are group means; whiskers are {level}% bootstrap intervals over "
        f"{stats['bootstrap_samples']:,} resamples (BCa). The dashed line is the model's global mean and the "
        "shaded band is the declared threshold around it. The verdict itself compares each region with "
        "everyone else (see the table), with intervals adjusted for the number of regions tested.",
        controls,
        graph("region-chart"),
    )

    rows = []
    for r in sorted(regions, key=lambda r: -r["n"]):
        ci = (f"[{fmt_meur(r['residual_ci_low'], True)}, {fmt_meur(r['residual_ci_high'], True)}]"
              if r["residual_ci_low"] is not None else "–")
        rows.append([
            r["group"], str(r["n"]), support_badge(r["verdict"]),
            fmt_meur(r["mean_residual"], True), ci, fmt_meur(r["residual_gap"], True),
            (f"[{fmt_meur(r['gap_ci_low'], True)}, {fmt_meur(r['gap_ci_high'], True)}]"
             if r.get("gap_ci_low") is not None else "–"),
            "yes" if r.get("gap_significant") else "no",
            fmt_meur(r["MAE"]), f"{r['mae_ratio']:.2f}×",
        ])
    table = section(
        "Region table",
        "Gap = region mean minus the mean of every other transfer. Its interval is a BCa bootstrap of that "
        "difference, Bonferroni-adjusted for the number of regions that meet minimum support; a gap is "
        "significant only if that interval excludes zero.",
        data_table(["Region", "n", "Support", "Mean error", f"{level}% CI", "Gap vs rest", "Gap CI (adjusted)",
                    "Significant?", "MAE", "MAE ratio"], rows, numeric_cols={1, 3, 5, 6, 8, 9}),
    )

    notes = []
    if hidden:
        notes.append(callout(
            "Groups too small to show",
            ", ".join("{} (n={})".format(r["group"], r["n"]) for r in hidden)
            + ": below the minimum of "
            f"n ≥ {card['audit_config']['min_reportable']} needed to report a number at all.",
            "info",
        ))
    small = [r for r in regions if str(r["verdict"]).startswith("inconclusive")]
    if small:
        big = max(small, key=lambda r: abs(r["residual_gap"]))
        notes.append(callout(
            "Read inconclusive groups with care",
            f"{big['group']} has the largest gap among small groups ({fmt_meur(big['residual_gap'], True)}), "
            f"but it rests on {big['n']} transfers and its interval is "
            f"{fmt_meur(big['residual_ci_high'] - big['residual_ci_low'])} wide. It is not a finding.",
            "warn",
        ))

    return dmc.Stack(
        [
            page_header("Regional disparity",
                        "Does the model overvalue or undervalue players from some regions?",
                        "tabler:world"),
            chart,
            *notes,
            table,
        ],
        gap="lg",
    )


@callback(Output("region-chart", "figure"), Input("region-metric", "value"), Input("color-scheme", "data"))
def region_chart(metric: str, scheme: str):
    stats = data.region_stats()
    thr = data.scorecard()["audit_config"]["thresholds"]
    t = tokens(scheme)
    m = METRICS[metric]
    regions = sorted(_reportable(stats), key=lambda r: r[m["col"]])

    if metric == "residual":
        centre = stats["global_mean_residual"]
        band = (centre - thr["bias_gap"], centre + thr["bias_gap"])
        centre_label = f"Global mean {fmt_meur(centre, True)}"
    else:
        centre = stats["global_mae"]
        band = (0, centre * thr["mae_ratio"])
        centre_label = f"Global MAE {fmt_meur(centre)}"

    fig = go.Figure()
    fig.add_vrect(x0=band[0], x1=band[1], fillcolor=t["band"], line_width=0, layer="below")
    fig.add_vline(x=centre, line_dash="dash", line_color=t["text_secondary"], line_width=1.5,
                  annotation_text=centre_label, annotation_position="top",
                  annotation_font={"color": t["text_secondary"], "size": 12})

    for conclusive in (True, False):
        subset = [r for r in regions if str(r["verdict"]).startswith("conclusive") == conclusive]
        if not subset:
            continue
        color = t["primary"] if conclusive else t["muted"]
        x = [r[m["col"]] for r in subset]
        lo = [r[m["lo"]] if r[m["lo"]] is not None else r[m["col"]] for r in subset]
        hi = [r[m["hi"]] if r[m["hi"]] is not None else r[m["col"]] for r in subset]
        fig.add_trace(go.Scatter(
            x=x, y=[r["group"] for r in subset], mode="markers",
            name="conclusive" if conclusive else f"inconclusive (n < {stats['min_support']})",
            marker={"size": 13, "color": color if conclusive else t["surface"],
                    "symbol": "circle", "line": {"color": color, "width": 2.5}},
            error_x={"type": "data", "symmetric": False, "array": [h - v for h, v in zip(hi, x)],
                     "arrayminus": [v - lo_ for v, lo_ in zip(x, lo)], "color": color,
                     "thickness": 2, "width": 6},
            customdata=[[r["n"], lo_, h, r["verdict"]] for r, lo_, h in zip(subset, lo, hi)],
            hovertemplate="<b>%{y}</b><br>%{x:.2f} M€  [%{customdata[1]:.2f}, %{customdata[2]:.2f}]"
                          "<br>n = %{customdata[0]} · %{customdata[3]}<extra></extra>",
        ))

    style_figure(fig, scheme, height=110 + 70 * len(regions))
    fig.update_xaxes(title_text=m["axis"])
    fig.update_yaxes(categoryorder="array", categoryarray=[r["group"] for r in regions], showgrid=False)
    fig.update_layout(margin={"l": 10, "r": 20, "t": 40, "b": 50})
    return fig
