"""App shell: header, navigation, colour-scheme toggle and page container."""

from __future__ import annotations

import os
import threading

import dash
import dash_mantine_components as dmc
from dash import Input, Output, State, clientside_callback, dcc, html

from app import REPO_ROOT
from app.components import icon
from app.theme import MANTINE_THEME

# dash-mantine-components v3 is built on Mantine 8, which needs React 19.
dash._dash_renderer._set_react_version("19.2.4")

app = dash.Dash(
    __name__,
    use_pages=True,
    pages_folder=str(REPO_ROOT / "app" / "pages"),
    assets_folder=str(REPO_ROOT / "app" / "assets"),
    title="Transfer Fee Fairness Audit",
    suppress_callback_exceptions=True,
)
server = app.server  # for gunicorn / waitress: ``app.main:server``

NAV_SECTIONS = ["Audit", "Model", "Methods", "About"]


def _nav() -> list:
    pages = sorted(dash.page_registry.values(), key=lambda p: p.get("order", 99))
    children = []
    for section_name in NAV_SECTIONS:
        links = [
            dmc.NavLink(
                label=p["name"],
                description=p.get("nav_hint"),
                href=p["relative_path"],
                leftSection=icon(p.get("icon", "tabler:point"), 20),
                active="exact",
                variant="light",
                style={"borderRadius": "var(--mantine-radius-md)"},
            )
            for p in pages
            if p.get("section") == section_name
        ]
        if links:
            children.append(dmc.Text(section_name, className="nav-section", tt="uppercase",
                                     mt="md", mb=4, px="sm"))
            children.extend(links)
    return children


header = dmc.AppShellHeader(
    dmc.Group(
        [
            dmc.Group(
                [
                    dmc.Burger(id="burger", size="sm", hiddenFrom="sm", opened=False),
                    html.Img(src=app.get_asset_url("img/ball.svg"), className="brand-ball", alt=""),
                    dmc.Stack(
                        [
                            dmc.Text("Transfer Fee Fairness Audit", className="brand-title"),
                            dmc.Text("Is the model accurate in the same way for everyone?",
                                     size="xs", className="brand-sub", visibleFrom="sm"),
                        ],
                        gap=0,
                    ),
                ],
                gap="sm",
                wrap="nowrap",
            ),
            dmc.Group(
                [
                    dmc.Tooltip(
                        dmc.Badge("Research use only", variant="outline", className="header-pill",
                                  leftSection=icon("tabler:flask", 12), visibleFrom="sm"),
                        label="Built on scraped Transfermarkt / FIFA data. See the model card.",
                    ),
                    dmc.Tooltip(
                        dmc.ActionIcon(icon("tabler:moon-stars", 18), id="scheme-toggle", variant="default",
                                       size="lg", radius="md", className="header-pill",
                                       **{"aria-label": "Toggle floodlights (dark mode)"}),
                        label="Floodlights on / off",
                    ),
                ],
                gap="sm",
            ),
        ],
        justify="space-between",
        wrap="nowrap",
        h="100%",
        px="md",
    )
)

navbar = dmc.AppShellNavbar(dmc.ScrollArea(_nav(), type="scroll"), p="sm")

app.layout = dmc.MantineProvider(
    id="mantine-provider",
    theme=MANTINE_THEME,
    forceColorScheme="light",
    children=[
        dcc.Store(id="color-scheme", storage_type="local", data="light"),
        dcc.Location(id="url"),
        dmc.AppShell(
            [
                header,
                navbar,
                dmc.AppShellMain(dmc.Container(dash.page_container, size="xl", px={"base": 0, "sm": "md"})),
            ],
            id="appshell",
            header={"height": 68},
            navbar={"width": 280, "breakpoint": "sm", "collapsed": {"mobile": True}},
            padding="lg",
        ),
    ],
)


clientside_callback(
    """(n, scheme) => (n ? (scheme === 'dark' ? 'light' : 'dark') : (scheme || 'light'))""",
    Output("color-scheme", "data"),
    Input("scheme-toggle", "n_clicks"),
    State("color-scheme", "data"),
)

clientside_callback(
    """(scheme) => scheme || 'light'""",
    Output("mantine-provider", "forceColorScheme"),
    Input("color-scheme", "data"),
)

clientside_callback(
    """(opened, navbar) => ({...navbar, collapsed: {mobile: !opened}})""",
    Output("appshell", "navbar"),
    Input("burger", "opened"),
    State("appshell", "navbar"),
)

# Close the mobile menu once a page is chosen.
clientside_callback(
    """(pathname) => false""",
    Output("burger", "opened"),
    Input("url", "pathname"),
    prevent_initial_call=True,
)


def _warm_model() -> None:
    """Fit or load the explorer in the background so model pages open fast."""
    from app.data import explorer, player_options

    ex = explorer()
    ex.shap_explainer()
    player_options()
    import lime.lime_tabular  # noqa: F401  (first import takes a couple of seconds)


# Warm on import so it also happens under a WSGI server (``waitress-serve app.main:server``).
threading.Thread(target=_warm_model, daemon=True).start()


def run() -> None:
    """Development server. For production use ``waitress-serve --port=8050 app.main:server``."""
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8050")),
        debug=os.environ.get("DASH_DEBUG", "0") == "1",
    )
