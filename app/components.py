"""Small, reusable layout pieces so every page reads as one system."""

from __future__ import annotations

import math

import dash_mantine_components as dmc
from dash import dcc
from dash_iconify import DashIconify

from app.theme import GRAPH_CONFIG


def icon(name: str, size: int = 18, **kwargs) -> DashIconify:
    return DashIconify(icon=name, width=size, **kwargs)


def page_header(title: str, subtitle: str, icon_name: str) -> dmc.Group:
    return dmc.Group(
        [
            dmc.ThemeIcon(icon(icon_name, 22), size=44, radius="md", variant="light"),
            dmc.Stack([dmc.Title(title, order=2), dmc.Text(subtitle, c="dimmed", size="sm")], gap=2),
        ],
        gap="md",
        mb="lg",
        wrap="nowrap",
        align="flex-start",
    )


def stat_tile(label: str, value: str, hint: str | None = None, badge=None) -> dmc.Card:
    """A stadium-scoreboard tile: white condensed numerals on deep green."""
    children = [
        dmc.Group([dmc.Text(label, size="xs", tt="uppercase", fw=700, className="score-label"), badge or None],
                  justify="space-between", wrap="nowrap"),
        dmc.Text(value, className="score-num", mt=8),
    ]
    if hint:
        children.append(dmc.Text(hint, size="xs", className="score-hint", mt=6))
    return dmc.Card(children, className="scoreboard")


def pitch_hero(kicker: str, title: str, subtitle: str, *extra) -> dmc.Box:
    """A banner over an illustrated pitch (``assets/img/pitch-hero.svg``)."""
    return dmc.Box(
        dmc.Stack(
            [
                dmc.Text(kicker, className="hero-kicker"),
                dmc.Text(title, className="hero-title"),
                dmc.Text(subtitle, className="hero-sub", size="sm"),
                *extra,
            ],
            gap=6,
            className="hero-content",
        ),
        className="pitch-hero",
        mb="lg",
    )


_VERDICTS = {
    "PASS": ("teal", "tabler:circle-check", "PASS"),
    "FAIL": ("red", "tabler:alert-octagon", "FAIL"),
    "INCONCLUSIVE": ("yellow", "tabler:help-circle", "INCONCLUSIVE"),
    "UNDETERMINED": ("yellow", "tabler:help-hexagon", "UNDETERMINED"),
}


def verdict_badge(status: str, size: str = "lg") -> dmc.Badge:
    color, icon_name, label = _VERDICTS.get(str(status).upper(), ("gray", "tabler:point", str(status)))
    return dmc.Badge(label, color=color, variant="light", size=size, leftSection=icon(icon_name, 14))


def support_badge(verdict: str) -> dmc.Badge:
    """Support level of a group, always as an icon + label (never colour alone)."""
    v = str(verdict)
    if v.startswith("conclusive"):
        return dmc.Badge("conclusive", color="pitch", variant="light", leftSection=icon("tabler:check", 12))
    if v.startswith("inconclusive"):
        return dmc.Badge(v, color="gray", variant="outline", leftSection=icon("tabler:question-mark", 12))
    return dmc.Badge(v, color="gray", variant="default", leftSection=icon("tabler:eye-off", 12))


def callout(title: str, children, kind: str = "info") -> dmc.Alert:
    colors = {"info": ("pitch", "tabler:ball-football"), "warn": ("yellow", "tabler:alert-triangle"),
              "good": ("teal", "tabler:circle-check"), "bad": ("red", "tabler:alert-octagon")}
    color, icon_name = colors[kind]
    return dmc.Alert(children, title=title, color=color, variant="light", radius="md",
                     icon=icon(icon_name, 20))


def section(title: str, description: str | None, *children) -> dmc.Card:
    head = [dmc.Text(title, className="section-title")]
    if description:
        head.append(dmc.Text(description, size="sm", c="dimmed"))
    return dmc.Card([dmc.Stack(head, gap=2, mb="md"), *children])


def graph(graph_id: str) -> dcc.Graph:
    return dcc.Graph(id=graph_id, config=GRAPH_CONFIG, style={"width": "100%"})


def fmt_meur(value, signed: bool = False, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.{digits}f} M€"


def fmt_pct(value, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value * 100:.{digits}f}%"


def data_table(head: list[str], rows: list[list], numeric_cols: set[int] = frozenset()) -> dmc.TableScrollContainer:
    def cell(i, v, tag):
        return tag(v, style={"textAlign": "right"} if i in numeric_cols else None)

    table = dmc.Table(
        [
            dmc.TableThead(dmc.TableTr([cell(i, h, dmc.TableTh) for i, h in enumerate(head)])),
            dmc.TableTbody([dmc.TableTr([cell(i, v, dmc.TableTd) for i, v in enumerate(r)]) for r in rows]),
        ],
        striped=True, highlightOnHover=True, verticalSpacing="sm", tabularNums=True,
    )
    return dmc.TableScrollContainer(table, minWidth=560)


def player_select(select_id: str, label: str = "Transfer") -> dmc.Select:
    """Searchable transfer picker, holdout transfers first."""
    from app import data

    return dmc.Select(
        id=select_id, label=label, data=data.player_options(), value=data.default_player(),
        searchable=True, nothingFoundMessage="No matching transfer", maxDropdownHeight=360,
        leftSection=icon("tabler:search", 16), radius="md", w="100%", allowDeselect=False,
    )
