"""The playbook: every technique, what it changed, and a page for each.

The overview answers "what role did each technique play?" in one chart: the
model with the technique against the model without it, on the same 2018
scorecard. Each card links to ``/techniques/<slug>`` (``app/pages/technique.py``)
for the full story. Numbers come from ``results/techniques.json``.
"""

from __future__ import annotations

import dash
import dash_mantine_components as dmc
from dash import Input, Output, callback, dcc

from app import data
from app.components import callout, icon, pitch_hero, section, stat_tile
from app.technique_catalog import CATALOG, ELSEWHERE, ROLES, STAGE_COLORS, headline, impact_overview
from app.technique_views import _graph

dash.register_page(__name__, path="/techniques", name="Techniques", order=7, section="Methods",
                   icon="tabler:soccer-field", nav_hint="What each technique changed")


def _card(title, stage, icon_name, line, href, role=None, measured=None):
    head = [dmc.ThemeIcon(icon(icon_name, 18), size=34, radius="md", variant="light",
                          color=STAGE_COLORS.get(stage, "gray")),
            dmc.Badge(stage, color=STAGE_COLORS.get(stage, "gray"), variant="light", size="xs")]
    body = [dmc.Group(head, justify="space-between"), dmc.Text(title, fw=700, size="sm"),
            dmc.Text(line, size="xs", c="dimmed")]
    if role:
        label, color, ic = ROLES[role]
        body.append(dmc.Badge(label, color=color, variant="outline", size="xs", leftSection=icon(ic, 11)))
    if measured:
        body.append(dmc.Text(measured, size="xs", fw=600, className="measured-line"))
    body.append(dmc.Group([dmc.Text("See what it changed" if role else "Open its page", size="xs", fw=700),
                           icon("tabler:arrow-right", 12)], gap=4, mt="auto", className="card-cta"))
    return dcc.Link(dmc.Card(dmc.Stack(body, gap=6, h="100%"), className="technique-card", padding="md", h="100%"),
                    href=href, className="card-link")


def _playbook(tech: dict) -> dmc.SimpleGrid:
    cards = [_card(t.title, t.stage, t.icon, t.question, f"/techniques/{t.slug}", t.role, headline(t.slug, tech))
             for t in CATALOG]
    cards += [_card(title, stage, ic, line, href) for title, stage, ic, line, href in ELSEWHERE]
    return dmc.SimpleGrid(cards, cols={"base": 1, "xs": 2, "md": 3, "xl": 4}, spacing="md")


def layout(**_):
    try:
        tech = data.techniques()
        imp = tech["impact"]
    except (data.ResultsMissing, KeyError) as exc:
        return callout("Technique results not found",
                       f"{exc}. Run `python scripts/run_audit.py` to regenerate results/techniques.json.", "warn")

    pairs = imp["pairs"]
    shipped = [t for t in CATALOG if t.role == "shipped"]
    flips = [t for t in CATALOG if t.slug in pairs and pairs[t.slug]["without"]["status"] != pairs[t.slug]["with"]["status"]]
    if imp["verdict_rule"]["without"]["status"] != imp["verdict_rule"]["with"]["status"]:
        flips.append(next(t for t in CATALOG if t.slug == "verdict-rule"))
    under = [t for t in CATALOG if t.slug in pairs and t.role == "rejected" and pairs[t.slug]["with"]["status"] == "PASS"]
    tiles = dmc.SimpleGrid([
        stat_tile("Techniques with a page", str(len(CATALOG)), f"+ {len(ELSEWHERE)} with their own audit page"),
        stat_tile("In the audited model", str(len(shipped)), ", ".join(t.title for t in shipped[:3]) + " …"),
        stat_tile("Flip the verdict", str(len(flips)), ", ".join(t.title for t in flips)),
        stat_tile("Close the gap, not adopted", str(len(under)), " · ".join(t.title for t in under)),
    ], cols={"base": 1, "sm": 2, "lg": 4}, spacing="lg")

    pipe = tech["pipeline"]
    return dmc.Stack([
        pitch_hero(
            "Methods · the full playbook",
            "What each technique changed",
            "Every technique scored twice on the same 2018 holdout: once with it, once without. The difference is "
            f"its measured role in the model. Trained on {', '.join(map(str, pipe['train_seasons']))}, judged on "
            f"{pipe['holdout_season']}, every group number with its bootstrap interval.",
        ),
        tiles,
        section("Impact at a glance",
                "Hollow: the model without the technique. Filled: with it (green, in the audited model; blue, tried "
                "and not adopted). Arrows run without → with.",
                dmc.Box(id="tech-overview-chart")),
        _overview_note(tech),
        section("The playbook", "Every technique, its measured effect, and a page with the full story.",
                _playbook(tech)),
    ], gap="lg")


def _overview_note(tech: dict):
    pairs = tech["impact"]["pairs"]
    ts, lf = pairs["temporal-split"], pairs["leak-free-fifa"]
    return callout(
        "Reading it",
        "The pipeline choices the audited model ships with make it look worse, not better: the random split "
        f"reports a gap of {ts['without']['max_gap']:.2f} M€ and the post-move FIFA join {lf['without']['max_gap']:.2f}, "
        f"against {ts['with']['max_gap']:.2f} once both are fixed. They were adopted for honesty, not score. The "
        "fairness interventions run the other way: only the two that use region at prediction time bring the gap "
        "under the threshold, and that is a policy choice the audit leaves open.",
        "info",
    )


@callback(Output("tech-overview-chart", "children"), Input("color-scheme", "data"))
def overview_chart(scheme: str):
    return _graph(impact_overview(data.techniques(), scheme))
