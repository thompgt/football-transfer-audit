"""Join bias: who gets lost or mismatched when transfers are joined to ratings."""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import plotly.graph_objects as go
from dash import Input, Output, callback

from app import data
from app.components import callout, data_table, fmt_pct, graph, page_header, section
from app.theme import style_figure, tokens

dash.register_page(__name__, path="/join-bias", name="Join bias", order=3, section="Audit",
                   icon="tabler:git-merge", nav_hint="Name collisions and attrition")

AXES = {
    "League_to": "Buying league",
    "League_from": "Selling league",
    "Season_transferred": "Season",
}


def layout(**_):
    try:
        amb = data.ambiguity()
        meta = data.run_metadata()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    named = amb[amb["Region"] != "Unmapped"]
    solid = named[named["n_transfers"] >= 30]
    hi = solid.loc[solid["ambiguous_rate"].idxmax()]
    lo = solid.loc[solid["ambiguous_rate"].idxmin()]

    finding = callout(
        "The join is where the evidence of bias is",
        dmc.Stack(
            [
                dmc.Text(
                    f"{fmt_pct(hi['ambiguous_rate'])} of {hi['Region']} transfers share a surname key with "
                    f"another player in the same FIFA edition, against {fmt_pct(lo['ambiguous_rate'])} for "
                    f"{lo['Region']} (regions with at least 30 transfers). Namesakes differ by about "
                    f"{solid['mean_overall_spread'].mean():.0f} rating points on average."
                ),
                dmc.Text(
                    "The original join resolved collisions by keeping the highest-rated namesake, so it "
                    "systematically gave some regions stronger players than they really were. The current "
                    "join only accepts matches with identity evidence (full name, or surname plus club), "
                    "and reports what it drops below."
                ),
            ],
            gap=6,
        ),
        "warn",
    )

    ambiguity_section = section(
        "Surname collisions by region",
        "Share of transfers whose surname matches more than one player in that season's FIFA edition.",
        graph("ambiguity-chart"),
        data_table(
            ["Region", "Transfers", "Ambiguous", "Rate", "Rating spread among namesakes"],
            [[r.Region, str(r.n_transfers), str(r.n_ambiguous), fmt_pct(r.ambiguous_rate),
              f"{r.mean_overall_spread:.1f}"]
             for r in amb.sort_values("ambiguous_rate", ascending=False).itertuples()],
            numeric_cols={1, 2, 3, 4},
        ),
    )

    attrition_section = section(
        "Join attrition",
        f"Overall, {fmt_pct(meta['match_rate'])} of in-scope transfers ({meta['n_matched']} of "
        f"{meta['n_transfers_in_scope']}) matched a FIFA record. The rest drop out, and not at random: "
        "every regional claim is a claim about the transfers that survived the join.",
        dmc.Group(
            [
                dmc.SegmentedControl(id="attrition-axis", value="League_to", radius="md", fullWidth=True,
                                     style={"maxWidth": 400},
                                     data=[{"value": k, "label": v} for k, v in AXES.items()]),
                dmc.NumberInput(id="attrition-min", label=None, value=10, min=1, max=200, step=5, w=150,
                                prefix="min rows ", radius="md"),
            ],
            justify="space-between",
            mb="sm",
        ),
        graph("attrition-chart"),
    )

    return dmc.Stack(
        [
            page_header("Join bias",
                        "Transfers and FIFA ratings share no ID. How they are joined decides who is in the data.",
                        "tabler:git-merge"),
            finding,
            dmc.SimpleGrid([ambiguity_section, attrition_section], cols={"base": 1, "xl": 2}, spacing="lg"),
        ],
        gap="lg",
    )


@callback(Output("ambiguity-chart", "figure"), Input("color-scheme", "data"))
def ambiguity_chart(scheme: str):
    t = tokens(scheme)
    amb = data.ambiguity().sort_values("ambiguous_rate")
    small = amb["n_transfers"] < 30
    fig = go.Figure(go.Bar(
        x=amb["ambiguous_rate"], y=amb["Region"], orientation="h",
        marker={"color": [t["muted"] if s else t["primary"] for s in small],
                "pattern": {"shape": ["/" if s else "" for s in small], "fgcolor": t["surface"]},
                "cornerradius": 4},
        text=[fmt_pct(v) for v in amb["ambiguous_rate"]], textposition="outside",
        textfont={"color": t["text_secondary"]}, cliponaxis=False,
        customdata=amb[["n_transfers", "n_ambiguous", "mean_overall_spread"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>%{x:.1%} ambiguous (%{customdata[1]} of %{customdata[0]})"
                      "<br>namesake rating spread %{customdata[2]:.1f}<extra></extra>",
    ))
    style_figure(fig, scheme, height=320)
    fig.update_xaxes(tickformat=".0%", title_text="Share of transfers with an ambiguous surname key",
                     range=[0, max(amb["ambiguous_rate"]) * 1.15])
    fig.update_yaxes(showgrid=False)
    fig.add_annotation(text="hatched: fewer than 30 transfers", xref="paper", yref="paper", x=1, y=-0.28,
                       showarrow=False, font={"size": 11, "color": t["text_secondary"]}, xanchor="right")
    fig.update_layout(margin={"l": 10, "r": 30, "t": 10, "b": 70})
    return fig


@callback(Output("attrition-chart", "figure"), Input("attrition-axis", "value"),
          Input("attrition-min", "value"), Input("color-scheme", "data"))
def attrition_chart(axis: str, min_rows, scheme: str):
    t = tokens(scheme)
    meta = data.run_metadata()
    att = data.attrition()
    sub = att[(att["axis"] == axis) & (att["n_rows"] >= (min_rows or 1))].copy()
    sub["value"] = sub["value"].astype(str).str.strip()
    sub = sub.sort_values("match_rate")
    fig = go.Figure(go.Bar(
        x=sub["match_rate"], y=sub["value"], orientation="h",
        marker={"color": t["primary"], "cornerradius": 4},
        customdata=sub[["n_matched", "n_rows"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>%{x:.1%} matched (%{customdata[0]} of %{customdata[1]})<extra></extra>",
    ))
    fig.add_vline(x=meta["match_rate"], line_dash="dash", line_color=t["text_secondary"], line_width=1.5,
                  annotation_text=f"overall {fmt_pct(meta['match_rate'])}", annotation_position="top",
                  annotation_font={"color": t["text_secondary"], "size": 12})
    style_figure(fig, scheme, height=max(260, 90 + 26 * len(sub)))
    fig.update_xaxes(tickformat=".0%", range=[0, 1.02], title_text="Share of transfers matched to a FIFA record")
    fig.update_yaxes(showgrid=False, type="category")
    fig.update_layout(margin={"l": 10, "r": 20, "t": 36, "b": 50})
    if sub.empty:
        fig.add_annotation(text="No groups with that many rows", showarrow=False,
                           font={"color": t["text_secondary"]})
    return fig
