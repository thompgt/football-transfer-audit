"""Proxy leakage: how much of the regional gap each feature carries."""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import Input, Output, callback

from app import data
from app.components import callout, data_table, fmt_meur, graph, page_header, section
from app.theme import style_figure, tokens
from fta.pipeline import FEATURE_NOTES

dash.register_page(__name__, path="/proxy-leakage", name="Proxy leakage", order=4, section="Audit",
                   icon="tabler:route", nav_hint="Where nationality can sneak in")


def layout(**_):
    try:
        leak = data.proxy_leakage()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    baseline = float(leak["baseline_max_gap"].iloc[0])
    top = leak.iloc[0]

    significant = leak[leak["gap_removed_ci_low"] > 0]
    proxies = leak[leak["between_region_effect"] > 0.1].sort_values("between_region_effect", ascending=False)
    explainer = callout(
        "What this test asks",
        dmc.Stack(
            [
                dmc.Text(
                    "A low importance for the explicit nationality flag does not show the model ignores "
                    "nationality: it can enter through correlated inputs. Two measurements, both on the audited "
                    "(season-deflated) forest. Refit: retrain without the feature and re-measure the largest gap "
                    "between a well-supported region and the rest; the interval is a paired bootstrap over the "
                    "same held-out transfers. Between-region effect: shuffling a feature within each region keeps "
                    "each region's distribution of it, shuffling across all regions does not. Both damage accuracy "
                    "equally, so the difference is the part of the gap that travels through the feature's "
                    "differences between regions, which is what a proxy is."
                ),
                dmc.Text(
                    f"Baseline gap: {fmt_meur(baseline)}. Largest refit reduction: {top['feature']} "
                    f"({fmt_meur(top['gap_removed'], True, 2)}, interval "
                    f"{fmt_meur(top['gap_removed_ci_low'], True, 2)} to {fmt_meur(top['gap_removed_ci_high'], True, 2)}). "
                    + (f"{len(significant)} feature(s) have an interval above zero: "
                       f"{', '.join(significant['feature'])}. " if len(significant) else
                       "No feature's refit interval excludes zero: with 191 held-out transfers the test cannot "
                       "single out one carrier of the gap. ")
                    + (f"The largest between-region effects are {', '.join(proxies['feature'].head(3))}: these "
                       "are the inputs whose regional differences carry gap, and the Counterfactual page re-maps "
                       "wage and reputation for that reason." if len(proxies) else "")
                ),
            ],
            gap=6,
        ),
        "info",
    )

    table = section(
        "Feature reference",
        "Inputs of the audited model, the refit result with its 95% paired interval, and the between-region effect.",
        data_table(
            ["Feature", "Meaning", "Gap after refit", "Gap removed", "95% interval", "Between-region effect"],
            [[r.feature, FEATURE_NOTES.get(r.feature, ""), fmt_meur(r.refit_max_gap, digits=2),
              fmt_meur(r.gap_removed, True, 2),
              f"{fmt_meur(r.gap_removed_ci_low, True, 2)} to {fmt_meur(r.gap_removed_ci_high, True, 2)}",
              fmt_meur(r.between_region_effect, True, 2)] for r in leak.itertuples()],
            numeric_cols={2, 3, 4, 5},
        ),
    )

    return dmc.Stack(
        [
            page_header("Proxy leakage",
                        "Which inputs carry the regional gap, including through the back door?",
                        "tabler:route"),
            explainer,
            section("Gap removed by refitting without each feature",
                    "Dots: reduction in the largest region-vs-rest gap; whiskers: 95% paired bootstrap interval. "
                    "Diamonds: between-region effect (permutation across minus within regions).",
                    graph("leakage-chart")),
            table,
        ],
        gap="lg",
    )


@callback(Output("leakage-chart", "figure"), Input("color-scheme", "data"))
def leakage_chart(scheme: str):
    t = tokens(scheme)
    leak = data.proxy_leakage().sort_values("gap_removed")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=leak["gap_removed"], y=leak["feature"], mode="markers", name="Refit: gap removed",
        marker={"size": 11, "color": [t["primary"] if lo > 0 else t["muted"] for lo in leak["gap_removed_ci_low"]]},
        error_x={"type": "data", "symmetric": False,
                 "array": (leak["gap_removed_ci_high"] - leak["gap_removed"]).tolist(),
                 "arrayminus": (leak["gap_removed"] - leak["gap_removed_ci_low"]).tolist(),
                 "color": t["text_secondary"], "thickness": 1.5, "width": 4},
        customdata=leak[["baseline_max_gap", "refit_max_gap", "gap_removed_ci_low", "gap_removed_ci_high"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>gap removed %{x:+.2f} M€ [%{customdata[2]:+.2f}, %{customdata[3]:+.2f}]<br>"
                      "baseline %{customdata[0]:.2f} → refit %{customdata[1]:.2f} M€<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=leak["between_region_effect"], y=leak["feature"], mode="markers", name="Between-region effect",
        marker={"size": 10, "symbol": "diamond", "color": t["accent"]},
        hovertemplate="<b>%{y}</b><br>between-region effect %{x:+.2f} M€<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    style_figure(fig, scheme, height=460)
    fig.update_xaxes(title_text="Reduction in largest region-vs-rest gap, M€")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(legend={"orientation": "h", "y": 1.08, "x": 0})
    return fig
