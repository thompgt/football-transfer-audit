"""Explore one transfer: predicted fee with its interval, and why."""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc

from app import data
from app.components import (
    callout,
    data_table,
    fmt_meur,
    fmt_pct,
    icon,
    page_header,
    player_select,
    section,
    stat_tile,
)
from app.theme import GRAPH_CONFIG, style_figure, tokens
from fta.explorer import LIME_SEEDS

dash.register_page(__name__, path="/predict", name="Explore a prediction", order=5, section="Model",
                   icon="tabler:target-arrow", nav_hint="Fee, interval and explanation")

POSITIONS = {0: "Goalkeeper", 1: "Defender", 2: "Midfielder", 3: "Forward"}


def layout(**_):
    ex = data.explorer()
    return dmc.Stack(
        [
            page_header("Explore a prediction",
                        "What the audited model predicts for a real transfer, how sure it is, and why.",
                        "tabler:target-arrow"),
            dmc.Card(
                dmc.Grid(
                    [
                        dmc.GridCol(player_select("predict-player"), span={"base": 12, "md": 8}),
                        dmc.GridCol(
                            dmc.Text(
                                f"Ranges are {int(ex.interval_level * 100)}% prediction intervals that scale with the "
                                "predicted fee (a percentage either side). On the "
                                f"held-out season they contained the real fee "
                                f"{fmt_pct(ex.holdout_coverage)} of the time.",
                                size="sm", c="dimmed"),
                            span={"base": 12, "md": 4},
                        ),
                    ],
                    align="flex-end",
                ),
            ),
            dcc.Loading(dmc.Box(id="predict-body"), type="dot", delay_show=300),
        ],
        gap="lg",
    )


def _interval_figure(point, low, high, actual, scheme):
    t = tokens(scheme)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[low, high], y=["fee", "fee"], mode="lines", line={"color": t["primary"], "width": 14},
        opacity=0.25, name="prediction interval", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=[point], y=["fee"], mode="markers", name="predicted",
        marker={"size": 18, "color": t["primary"], "line": {"color": t["surface"], "width": 2}},
        hovertemplate=f"Predicted %{{x:.1f}} M€<br>interval {low:.1f}–{high:.1f} M€<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[actual], y=["fee"], mode="markers", name="actual fee",
        marker={"size": 18, "symbol": "diamond", "color": t["accent"], "line": {"color": t["surface"], "width": 2}},
        hovertemplate="Actual %{x:.1f} M€<extra></extra>",
    ))
    style_figure(fig, scheme, height=150)
    hi = max(high, actual) * 1.1
    fig.update_xaxes(title_text="Transfer fee, M€", range=[0, hi])
    fig.update_yaxes(visible=False)
    fig.update_layout(margin={"l": 10, "r": 20, "t": 30, "b": 45})
    return fig


def _contribution_figure(names, values, scheme, xlabel):
    t = tokens(scheme)
    order = np.argsort(np.abs(values))
    names = [names[i] for i in order]
    values = [values[i] for i in order]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker={"color": [t["primary"] if v >= 0 else t["negative"] for v in values], "cornerradius": 4},
        text=[f"{v:+.2f}" for v in values], textposition="outside", cliponaxis=False,
        textfont={"color": t["text_secondary"], "size": 12},
        hovertemplate="<b>%{y}</b><br>%{x:+.2f} M€<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=t["axis"], line_width=1)
    style_figure(fig, scheme, height=60 + 34 * len(names))
    span = max(abs(min(values)), abs(max(values))) * 1.3 or 1
    fig.update_xaxes(title_text=xlabel, range=[min(0, min(values)) - span * 0.25, max(0, max(values)) + span * 0.25])
    fig.update_yaxes(showgrid=False, automargin=True)
    fig.update_layout(margin={"l": 10, "r": 30, "t": 10, "b": 50})
    return fig


def _lime_panel(ex, idx, season, scheme):
    """LIME averaged over several seeds, with the seed-to-seed spread as error bars."""
    lime = ex.lime_explanation(ex.X.loc[[idx]], season)
    lime = lime[lime["weight"].abs() > 0].copy()
    fig = _contribution_figure(list(lime["rule"]), lime["weight"].to_numpy(), scheme, "LIME local weight, M€")
    order = np.argsort(np.abs(lime["weight"].to_numpy()))
    fig.data[0].error_x = {"type": "data", "array": lime["weight_sd"].to_numpy()[order].tolist(),
                           "color": tokens(scheme)["text_secondary"], "thickness": 1.5}
    top = lime.sort_values("weight", key=abs, ascending=False).head(5)
    unstable = top[top["top_k_share"] < 1.0]
    stability = (f"Across {len(LIME_SEEDS)} LIME seeds the top five features "
                 + ("were the same every time." if unstable.empty else
                    f"changed: {', '.join(unstable['feature'])} dropped out of the top five in some runs.")
                 + " Whiskers show one standard deviation across seeds; a whisker longer than its bar means "
                   "LIME cannot tell that feature's sign.")
    return dmc.Stack([
        dmc.Text("LIME fits a simple local model around this player. Weights describe the audited model's "
                 "behaviour, not what the market pays. Binary and ordinal inputs are treated as categories.",
                 size="sm", c="dimmed"),
        dcc.Graph(figure=fig, config=GRAPH_CONFIG),
        dmc.Text(stability, size="sm"),
    ], gap="xs")


@callback(Output("predict-body", "children"), Input("predict-player", "value"), Input("color-scheme", "data"))
def predict_body(player_id, scheme):
    if player_id is None:
        return dmc.Text("Pick a transfer.", c="dimmed")
    ex = data.explorer()
    idx = int(player_id)
    row = ex.df.loc[idx]
    season = int(row["Season_transferred"])
    X_row = ex.X.loc[[idx]]
    point, low, high = (float(v[0]) for v in ex.predict_interval(X_row, [season]))
    actual = float(row["Transfer_fee_in_mln"])
    in_sample = not ex.is_holdout(idx)

    warn = callout(
        "This transfer was in the training data",
        "The model saw this fee while it was fitted, so how close it gets says little about how well it "
        "predicts. Pick a 2018 transfer for an honest out-of-sample view.",
        "warn",
    ) if in_sample else None

    error = point - actual
    within = low <= actual <= high
    tiles = dmc.SimpleGrid(
        [
            stat_tile("Actual fee", fmt_meur(actual, digits=1), f"{season} transfer window"),
            stat_tile("Predicted fee", fmt_meur(point, digits=1),
                      f"{int(ex.interval_level * 100)}% interval {low:.1f}–{high:.1f} M€"),
            stat_tile("Error", fmt_meur(error, signed=True, digits=1),
                      "positive = model overvalues",
                      dmc.Badge("inside interval" if within else "outside interval",
                                color="teal" if within else "orange", variant="light", size="sm")),
            stat_tile("Split", "Holdout" if not in_sample else "Training",
                      "out of sample" if not in_sample else "in sample"),
        ],
        cols={"base": 1, "sm": 2, "lg": 4},
        spacing="lg",
    )

    player = dmc.Card(
        dmc.Group(
            [
                dmc.Stack(
                    [
                        dmc.Text(row["Name"], fw=700, size="xl"),
                        dmc.Text(f"{row['Team_from']} → {row['Team_to']} · {str(row['League_to']).strip()}",
                                 c="dimmed", size="sm"),
                    ],
                    gap=2,
                ),
                dmc.Group(
                    [
                        dmc.Badge(f"{row['Nationality']}", variant="light", leftSection=icon("tabler:flag", 12)),
                        dmc.Badge(row["Region"], variant="outline"),
                        dmc.Badge(f"age {int(row['Age'])}", variant="default"),
                        dmc.Badge(POSITIONS.get(int(row["Position_Feature"]), "?"), variant="default"),
                        dmc.Tooltip(dmc.Badge(f"match: {row['match_tier']}", variant="default"),
                                    label="How this transfer was joined to its FIFA rating"),
                    ],
                    gap=6,
                ),
            ],
            justify="space-between",
        ),
    )

    contribs, base = ex.shap_contributions(X_row, [season])
    shap_vals = contribs.iloc[0].to_numpy()
    shap_panel = dmc.Stack(
        [
            dmc.Text(
                f"Starts from the model's average prediction for {season} ({fmt_meur(float(base[0]), digits=1)}). "
                "Blue features push this player's predicted fee up, red push it down. Bars add up to the prediction.",
                size="sm", c="dimmed"),
            dcc.Graph(figure=_contribution_figure(ex.features, shap_vals, scheme, "SHAP contribution, M€"),
                      config=GRAPH_CONFIG),
        ],
        gap="xs",
    )

    lime_panel = _lime_panel(ex, idx, season, scheme)

    inputs_panel = data_table(
        ["Feature", "Value for this transfer", "Training median"],
        [[f, f"{X_row.iloc[0][f]:.1f}", f"{ex.X.loc[ex.split.train_idx, f].median():.1f}"] for f in ex.features],
        numeric_cols={1, 2},
    )

    explain = section(
        "Why this prediction",
        None,
        dmc.Tabs(
            [
                dmc.TabsList([
                    dmc.TabsTab("SHAP", value="shap", leftSection=icon("tabler:chart-bar", 16)),
                    dmc.TabsTab("LIME", value="lime", leftSection=icon("tabler:lemon-2", 16)),
                    dmc.TabsTab("Model inputs", value="inputs", leftSection=icon("tabler:table", 16)),
                ]),
                dmc.TabsPanel(shap_panel, value="shap", pt="md"),
                dmc.TabsPanel(lime_panel, value="lime", pt="md"),
                dmc.TabsPanel(inputs_panel, value="inputs", pt="md"),
            ],
            value="shap",
        ),
    )

    return dmc.Stack(
        [
            c for c in [
                warn,
                player,
                tiles,
                section("Predicted fee and interval", None,
                        dcc.Graph(figure=_interval_figure(point, low, high, actual, scheme), config=GRAPH_CONFIG)),
                explain,
            ] if c is not None
        ],
        gap="lg",
    )
