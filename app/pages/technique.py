"""One page per technique: where it acts, what it changed, how it works.

Served at ``/techniques/<slug>`` for every entry of ``app.technique_catalog.CATALOG``.
"""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
from dash import Input, Output, callback, dcc

from app import data
from app.components import callout, icon, section
from app.technique_catalog import (
    BY_SLUG,
    CATALOG,
    MECHANISM,
    ROLES,
    STAGE_COLORS,
    impact_panel,
    pipeline_strip,
)
from app.technique_views import how_it_works

dash.register_page(__name__, path_template="/techniques/<slug>", name="Technique", order=99,
                   title="Technique · Transfer Fee Fairness Audit")


def _nav(slug: str) -> dmc.Group:
    i = [t.slug for t in CATALOG].index(slug)
    prev_t, next_t = CATALOG[i - 1], CATALOG[(i + 1) % len(CATALOG)]
    return dmc.Group([
        dcc.Link(dmc.Group([icon("tabler:arrow-left", 14), dmc.Text(prev_t.title, size="sm")], gap=4),
                 href=f"/techniques/{prev_t.slug}", className="card-link"),
        dcc.Link(dmc.Group([dmc.Text(next_t.title, size="sm"), icon("tabler:arrow-right", 14)], gap=4),
                 href=f"/techniques/{next_t.slug}", className="card-link"),
    ], justify="space-between")


def layout(slug: str | None = None, **_):
    t = BY_SLUG.get(slug or "")
    if t is None:
        return callout("No such technique", dcc.Link("Back to all techniques", href="/techniques"), "warn")
    try:
        data.techniques()["impact"]
    except (data.ResultsMissing, KeyError) as exc:
        return callout("Technique results not found",
                       f"{exc}. Run `python scripts/run_audit.py` to regenerate results/techniques.json.", "warn")

    role_label, role_color, role_icon = ROLES[t.role]
    color = STAGE_COLORS.get(t.stage, "pitch")
    header = dmc.Card(dmc.Stack([
        dcc.Link(dmc.Group([icon("tabler:arrow-left", 14), dmc.Text("All techniques", size="sm")], gap=4),
                 href="/techniques", className="card-link"),
        dmc.Group([
            dmc.ThemeIcon(icon(t.icon, 26), size=52, radius="md", variant="light", color=color),
            dmc.Stack([
                dmc.Group([dmc.Badge(t.stage, color=color, variant="light"),
                           dmc.Badge(role_label, color=role_color, variant="outline", leftSection=icon(role_icon, 12))],
                          gap=6),
                dmc.Title(t.title, order=2),
                dmc.Text(t.question, c="dimmed"),
            ], gap=4),
        ], gap="md", wrap="nowrap", align="flex-start"),
    ], gap="md"))

    return dmc.Stack([
        header,
        section("Where it acts", "The audit pipeline, left to right. The lit stage is where this technique acts.",
                pipeline_strip(t)),
        dcc.Store(id="technique-slug", data=t.slug),
        dcc.Loading(dmc.Box(id="technique-body"), type="dot", color="#22a855"),
        _nav(t.slug),
    ], gap="lg")


@callback(Output("technique-body", "children"), Input("technique-slug", "data"), Input("color-scheme", "data"))
def technique_body(slug: str, scheme: str):
    t = BY_SLUG[slug]
    tech = data.techniques()
    mechanism = MECHANISM.get(slug)
    how = mechanism(tech, scheme) if mechanism else how_it_works(t.question)
    return dmc.Stack([
        section("What it changed",
                "The model with this technique against the model without it, on the same scorecard."
                if t.impact == "pair" else None,
                impact_panel(t, tech, scheme)),
        section("How it works", f"Code: {t.where}", how),
    ], gap="lg")
