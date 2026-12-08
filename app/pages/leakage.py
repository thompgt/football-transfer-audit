"""Proxy leakage: how much of the regional gap each feature carries."""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import Input, Output, callback

from app import data
from app.components import callout, data_table, fmt_meur, graph, page_header, section
from app.theme import style_figure, tokens

dash.register_page(__name__, path="/proxy-leakage", name="Proxy leakage", order=4, section="Audit",
                   icon="tabler:route", nav_hint="Where nationality can sneak in")

FEATURE_NOTES = {
    "Contract_Duration": "Years left on contract at the move",
    "Age_Feature": "Player age at the move",
    "Financial_Strength": "Buying league's 3-season median fee (training fold only)",
    "Ability_Overall": "FIFA overall rating, edition before the window",
    "Ability_Potential": "FIFA potential rating, same edition",
    "xG_Proxy": "Finishing + positioning (a proxy, not measured xG)",
    "xA_Proxy": "Vision + crossing (a proxy, not measured xA)",
    "Passport_Premium": "1 if a top-10 footballing nationality",
    "Position_Feature": "0 GK · 1 DEF · 2 MID · 3 FWD",
    "Home_Nation_Transfer": "1 if moving to a league in the player's own country",
}


def layout(**_):
    try:
        leak = data.proxy_leakage()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    baseline = float(leak["baseline_max_gap"].iloc[0])
    top = leak.iloc[0]

    explainer = callout(
        "What this test asks",
        dmc.Stack(
            [
                dmc.Text(
                    "A low importance for the explicit nationality flag does not show the model ignores "
                    "nationality: it can enter through correlated inputs such as the buying league. For each "
                    "feature, the test shuffles its values and measures how much the largest regional gap "
                    "shrinks. Positive bars carry part of the gap; values near zero carry none."
                ),
                dmc.Text(
                    f"Baseline largest gap among adequately sized regions: {fmt_meur(baseline)} "
                    "(measured on the raw-fee model, as in scripts/run_audit.py). "
                    f"Largest reduction: {top['feature']} ({fmt_meur(top['gap_removed'], True, 3)}). "
                    "All of these effects are small because the baseline gap itself is small."
                ),
            ],
            gap=6,
        ),
        "info",
    )

    table = section(
        "Feature reference",
        "Inputs of the ten-factor model and what the permutation did to the gap.",
        data_table(
            ["Feature", "Meaning", "Gap after shuffling", "Gap removed"],
            [[r.feature, FEATURE_NOTES.get(r.feature, ""), fmt_meur(r.permuted_max_gap, digits=3),
              fmt_meur(r.gap_removed, True, 3)] for r in leak.itertuples()],
            numeric_cols={2, 3},
        ),
    )

    return dmc.Stack(
        [
            page_header("Proxy leakage",
                        "Which inputs carry the regional gap, including through the back door?",
                        "tabler:route"),
            explainer,
            section("Share of the largest regional gap carried by each feature",
                    "Blue bars shrink the gap when shuffled; red bars widen it (shuffling made it worse).",
                    graph("leakage-chart")),
            table,
        ],
        gap="lg",
    )


@callback(Output("leakage-chart", "figure"), Input("color-scheme", "data"))
def leakage_chart(scheme: str):
    t = tokens(scheme)
    leak = data.proxy_leakage().sort_values("gap_removed")
    fig = go.Figure(go.Bar(
        x=leak["gap_removed"], y=leak["feature"], orientation="h",
        marker={"color": [t["primary"] if v > 0 else t["negative"] for v in leak["gap_removed"]],
                "cornerradius": 4},
        customdata=leak[["baseline_max_gap", "permuted_max_gap"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>gap removed %{x:+.3f} M€<br>"
                      "baseline %{customdata[0]:.3f} → shuffled %{customdata[1]:.3f} M€<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    style_figure(fig, scheme, height=420)
    fig.update_xaxes(title_text="Reduction in largest regional gap when shuffled, M€")
    fig.update_yaxes(showgrid=False)
    return fig
