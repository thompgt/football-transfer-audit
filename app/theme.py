"""Colour tokens, the Mantine theme and Plotly styling, for light and dark mode.

Colours follow a validated categorical/diverging/status palette. Dark mode
uses its own steps chosen for the dark surface, not an automatic inversion.
Roles, not raw hex, are used everywhere else in the app.
"""

from __future__ import annotations

import plotly.graph_objects as go

TOKENS = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "text_secondary": "#666666",
        "grid": "#e6e6e6",
        "axis": "#bdbdbd",
        "primary": "#257de0",   # conclusive / series 1 / "raises the fee"
        "negative": "#ec4647",  # "lowers the fee" (diverging pair with primary)
        "muted": "#a3a3a3",     # inconclusive groups
        "accent": "#f47230",    # series 2: actual fee, reference marks
        "band": "rgba(37,125,224,0.10)",
    },
    "dark": {
        "surface": "#1f1f1f",
        "text": "#efefef",
        "text_secondary": "#9c9c9c",
        "grid": "#333333",
        "axis": "#555555",
        "primary": "#338ced",
        "negative": "#eb6263",
        "muted": "#6b6b6b",
        "accent": "#e76624",
        "band": "rgba(51,140,237,0.14)",
    },
}

# Status colours are reserved for verdicts and always ship with an icon + label.
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}

FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)

MANTINE_THEME = {
    "primaryColor": "blue",
    "fontFamily": FONT_STACK,
    "headings": {"fontFamily": FONT_STACK, "fontWeight": "650"},
    "defaultRadius": "md",
    "components": {
        "Card": {"defaultProps": {"withBorder": True, "radius": "lg", "padding": "lg"}},
        "Paper": {"defaultProps": {"radius": "lg"}},
    },
}


def tokens(scheme: str | None) -> dict:
    return TOKENS["dark" if scheme == "dark" else "light"]


def style_figure(fig: go.Figure, scheme: str | None, height: int = 380) -> go.Figure:
    """Recessive axes and grid, transparent background, theme-aware text."""
    t = tokens(scheme)
    fig.update_layout(
        template="plotly_dark" if scheme == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_STACK, "color": t["text"], "size": 13},
        height=height,
        margin={"l": 10, "r": 20, "t": 20, "b": 40},
        hoverlabel={"bgcolor": t["surface"], "bordercolor": t["axis"],
                    "font": {"color": t["text"], "family": FONT_STACK}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0,
                "font": {"color": t["text_secondary"]}},
        bargap=0.35,
    )
    fig.update_xaxes(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False,
                     tickfont={"color": t["text_secondary"]}, title_font={"color": t["text_secondary"]})
    fig.update_yaxes(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False,
                     tickfont={"color": t["text_secondary"]}, title_font={"color": t["text_secondary"]})
    return fig


GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                "toImageButtonOptions": {"scale": 2}}
