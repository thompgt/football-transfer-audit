"""Counterfactuals: same player, different nationality. What does the model do?"""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc

from app import data
from app.components import (
    callout,
    data_table,
    fmt_meur,
    graph,
    icon,
    page_header,
    player_select,
    section,
    stat_tile,
)
from app.theme import GRAPH_CONFIG, style_figure, tokens
from fta.config import MIN_SUPPORT
from fta.features import TOP_NATIONS

dash.register_page(__name__, path="/counterfactual", name="Counterfactual", order=6, section="Model",
                   icon="tabler:arrows-exchange", nav_hint="Change only the nationality")

def _nationalities() -> list[str]:
    return sorted(data.explorer().df["Nationality"].dropna().unique().tolist())


def layout(**_):
    nat = _nationalities()
    return dmc.Stack(
        [
            page_header("Counterfactual",
                        "Hold ability, age, contract and destination fixed. Change only where the player is from.",
                        "tabler:arrows-exchange"),
            callout(
                "What this can and cannot show",
                "In this model nationality reaches the prediction through one explicit input, the "
                "home-nation-move flag, and indirectly through inputs that differ by region. The page shows two "
                "counterfactuals: flags only (the explicit path), and flags plus wage and FIFA reputation moved "
                "to the target region's distribution at the same within-region rank (one indirect path, under a "
                "stated assumption). Neither touches the FIFA ability ratings. The Proxy leakage page measures "
                "which inputs carry the regional gap.",
                "info",
            ),
            dmc.Card(
                dmc.Grid(
                    [
                        dmc.GridCol(player_select("cf-player"), span={"base": 12, "md": 8}),
                        dmc.GridCol(
                            dmc.Select(id="cf-nationality", label="As if the player were from", data=nat,
                                       value="Ghana", searchable=True, allowDeselect=False, radius="md",
                                       leftSection=icon("tabler:flag", 16)),
                            span={"base": 12, "md": 4},
                        ),
                    ],
                ),
            ),
            dcc.Loading(dmc.Box(id="cf-body"), type="dot", delay_show=300),
            section(
                "Across the 2018 holdout: what a home-nation move is worth to the model",
                "For every held-out transfer: predicted fee with the home-nation flag switched on, minus "
                "with it off. Everything else held fixed. Each dot is one transfer.",
                graph("cf-population"),
            ),
        ],
        gap="lg",
    )


@callback(Output("cf-body", "children"), Input("cf-player", "value"), Input("cf-nationality", "value"),
          Input("color-scheme", "data"))
def cf_body(player_id, nationality, scheme):
    if player_id is None or nationality is None:
        return dmc.Text("Pick a transfer and a nationality.", c="dimmed")
    ex = data.explorer()
    idx = int(player_id)
    row = ex.df.loc[idx]
    season = int(row["Season_transferred"])

    original = ex.X.loc[[idx]]
    cf = pd.DataFrame([ex.nationality_features(row, nationality, ex.features)], index=[idx])
    proxy_row, proxy_notes = ex.proxy_counterfactual(row, nationality, ex.features)
    cf_proxy = pd.DataFrame([proxy_row], index=[idx])
    p0, lo0, hi0 = (float(v[0]) for v in ex.predict_interval(original, [season]))
    p1, lo1, hi1 = (float(v[0]) for v in ex.predict_interval(cf, [season]))
    p2, lo2, hi2 = (float(v[0]) for v in ex.predict_interval(cf_proxy, [season]))
    delta = p1 - p0
    flags = ex.nationality_flags()
    changed = [f for f in flags if original.iloc[0][f] != cf.iloc[0][f]]

    if not changed:
        verdict = callout(
            "No input changed",
            f"{row['Nationality']} and {nationality} give the same value for every nationality input "
            f"({', '.join(flags)}), so the model cannot tell them apart. The buying club plays in "
            f"{row.get('league_country_to') or 'an unmapped country'}: pick that nationality to switch the "
            "home-nation flag."
            + (f" Top-10 nation: {'yes' if nationality in TOP_NATIONS else 'no'}."
               if "Passport_Premium" in flags else ""),
            "info",
        )
    else:
        within_noise = abs(delta) < (hi0 - lo0) / 2
        verdict = callout(
            "Model treats this player differently" if not within_noise else "Change is within the model's uncertainty",
            f"Changing {row['Name']} from {row['Nationality']} to {nationality} moves the predicted fee by "
            f"{fmt_meur(delta, signed=True)}. The {int(ex.interval_level * 100)}% interval is "
            f"{fmt_meur(hi0 - lo0, digits=1)} wide, so this shift is "
            f"{'small relative to' if within_noise else 'large relative to'} the model's own uncertainty.",
            "info" if within_noise else "warn",
        )

    t = tokens(scheme)
    fig = go.Figure()
    traces = [(f"as {row['Nationality']}", p0, lo0, hi0, t["muted"]),
              (f"as {nationality}, flags only", p1, lo1, hi1, t["primary"])]
    if proxy_notes["mapped"]:
        traces.append((f"as {nationality}, + wage & reputation", p2, lo2, hi2, t["series3"]))
    for label, p, lo, hi, color in traces:
        fig.add_trace(go.Scatter(
            x=[p], y=[label], mode="markers", name=label,
            marker={"size": 16, "color": color, "line": {"color": t["surface"], "width": 2}},
            error_x={"type": "data", "symmetric": False, "array": [hi - p], "arrayminus": [p - lo],
                     "color": color, "thickness": 2, "width": 6},
            hovertemplate=f"<b>{label}</b><br>%{{x:.1f}} M€ ({lo:.1f}–{hi:.1f})<extra></extra>",
        ))
    fig.add_vline(x=float(row["Transfer_fee_in_mln"]), line_dash="dot", line_color=t["accent"], line_width=2,
                  annotation_text="actual fee", annotation_position="top",
                  annotation_font={"color": t["text_secondary"], "size": 12})
    style_figure(fig, scheme, height=150 + 40 * len(traces))
    fig.update_xaxes(title_text="Predicted fee, M€", rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(showlegend=False, margin={"l": 10, "r": 20, "t": 30, "b": 45})

    return dmc.Stack(
        [
            dmc.SimpleGrid(
                [
                    stat_tile(f"As {row['Nationality']}", fmt_meur(p0, digits=1), "original prediction"),
                    stat_tile(f"As {nationality}, flags only", fmt_meur(p1, digits=1),
                              f"{fmt_meur(delta, signed=True)} vs original"),
                    stat_tile(f"As {nationality}, + proxies", fmt_meur(p2, digits=1) if proxy_notes["mapped"] else "–",
                              f"{fmt_meur(p2 - p0, signed=True)} vs original" if proxy_notes["mapped"]
                              else f"not mapped: {proxy_notes['skipped']}"),
                ],
                cols={"base": 1, "sm": 3},
                spacing="lg",
            ),
            verdict,
            _proxy_note(row, nationality, proxy_notes, p0, p2),
            dmc.SimpleGrid(
                [
                    section("Prediction with interval", None, dcc.Graph(figure=fig, config=GRAPH_CONFIG)),
                    section(
                        "Inputs that changed",
                        "Everything else is identical. Proxies appear only in the re-mapped scenario.",
                        data_table(
                            ["Feature", f"As {row['Nationality']}", f"As {nationality}"],
                            [[f, f"{original.iloc[0][f]:.0f}", f"{cf.iloc[0][f]:.0f}"] for f in flags]
                            + [[f"{f} (proxy, re-mapped)", f"{m['from']:.2f}", f"{m['to']:.2f}"]
                               for f, m in proxy_notes["mapped"].items()],
                            numeric_cols={1, 2},
                        ),
                    ),
                ],
                cols={"base": 1, "lg": 2},
                spacing="lg",
            ),
        ],
        gap="lg",
    )


def _proxy_note(row, nationality, notes, p0, p2):
    if not notes["mapped"]:
        return callout("Proxies not re-mapped",
                       f"Wage and reputation stay as they are: {notes['skipped']}.", "info")
    moves = "; ".join(f"{f} from the {m['percentile']:.0%} point of {notes['source_region']} to the same point "
                      f"of {notes['target_region']}" for f, m in notes["mapped"].items())
    return callout(
        "With nationality's indirect path",
        f"Nationality also travels through status inputs that differ by region. The third scenario moves "
        f"{moves}, then predicts again: {fmt_meur(p2 - p0, signed=True)} against the original. This assumes "
        "those inputs follow region at a fixed within-region rank. It is a modelled path, not a causal estimate, "
        "and it still leaves the FIFA ratings themselves untouched.",
        "warn" if abs(p2 - p0) > 1 else "info",
    )


@callback(Output("cf-population", "figure"), Input("color-scheme", "data"))
def cf_population(scheme):
    t = tokens(scheme)
    effect = data.explorer().flag_flip_effect("Home_Nation_Transfer")
    counts = effect["Region"].value_counts()
    regions = counts.index.tolist()[::-1]  # largest at the top
    fig = go.Figure()
    for region in regions:
        sub = effect[effect["Region"] == region]
        solid = counts[region] >= MIN_SUPPORT
        color = t["primary"] if solid else t["muted"]
        fig.add_trace(go.Box(
            x=sub["flag_effect"], y=[f"{region} (n={counts[region]})"] * len(sub), name=region,
            orientation="h", boxpoints="all", jitter=0.5, pointpos=0, fillcolor="rgba(0,0,0,0)",
            line={"color": color, "width": 1.5}, marker={"color": color, "size": 6, "opacity": 0.7},
            customdata=sub[["Name", "Nationality"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>flag worth %{x:+.2f} M€<extra></extra>",
        ))
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    style_figure(fig, scheme, height=120 + 55 * len(regions))
    fig.update_xaxes(title_text="Predicted fee with flag on − with flag off, M€")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(showlegend=False)
    fig.add_annotation(text=f"grey: fewer than {MIN_SUPPORT} held-out transfers", xref="paper", yref="paper",
                       x=1, y=1.02, showarrow=False, xanchor="right", yanchor="bottom",
                       font={"size": 11, "color": t["text_secondary"]})
    return fig
