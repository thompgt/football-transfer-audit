"""Colour tokens, the Mantine theme and Plotly styling, for light and dark mode.

The look is a football pitch: mown-stripe greens for the frame, white
"crossbar" accents, and condensed display type. Chart colours stay a
validated categorical/diverging pair so the data still reads first: pitch
green for the main series and "raises the fee", a red-card red for "lowers the
fee", and a golden-boot amber for reference marks such as the actual fee.
Dark mode is a floodlit night match with its own steps, not an inversion.
Roles, not raw hex, are used everywhere else in the app.
"""

from __future__ import annotations

import plotly.graph_objects as go

TOKENS = {
    "light": {
        "surface": "#ffffff",
        "text": "#10231a",
        "text_secondary": "#5b6b62",
        "grid": "#e3ebe5",
        "axis": "#b7c6bc",
        "primary": "#178a3e",   # conclusive / series 1 / "raises the fee"
        "negative": "#d7263d",  # "lowers the fee" (diverging pair with primary)
        "muted": "#a3ada6",     # inconclusive groups
        "accent": "#d98a00",    # series 2: actual fee, reference marks
        "series3": "#2f6fb5",   # a third categorical series (kit blue)
        "series4": "#7a4bb3",
        "band": "rgba(23,138,62,0.10)",
    },
    "dark": {
        "surface": "#12241a",
        "text": "#eef5f0",
        "text_secondary": "#9db3a5",
        "grid": "#223a2b",
        "axis": "#3d5a48",
        "primary": "#3ccf6e",
        "negative": "#ff5a6e",
        "muted": "#5f7468",
        "accent": "#f5b301",
        "series3": "#6aa9f0",
        "series4": "#b48cf0",
        "band": "rgba(60,207,110,0.14)",
    },
}

# Status colours are reserved for verdicts and always ship with an icon + label.
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}

FONT_STACK = "'Barlow', 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
DISPLAY_STACK = "'Bebas Neue', 'Oswald', Impact, 'Arial Narrow', sans-serif"
NUMBER_STACK = "'Barlow Condensed', 'Arial Narrow', 'Segoe UI', sans-serif"

# Ten shades from chalk-line pale to deep floodlit green.
PITCH = ["#e9f8ee", "#cfeedb", "#a3deb9", "#72cc93", "#4bbd74", "#31b261",
         "#22a855", "#178a3e", "#0f7434", "#065c28"]

MANTINE_THEME = {
    "primaryColor": "pitch",
    "primaryShade": {"light": 7, "dark": 5},
    "colors": {"pitch": PITCH},
    "fontFamily": FONT_STACK,
    "fontFamilyMonospace": "'JetBrains Mono', Consolas, monospace",
    "headings": {"fontFamily": DISPLAY_STACK, "fontWeight": "400"},
    "defaultRadius": "md",
    "components": {
        "Card": {"defaultProps": {"withBorder": True, "radius": "lg", "padding": "lg"}},
        "Paper": {"defaultProps": {"radius": "lg"}},
        "Badge": {"defaultProps": {"radius": "sm"}},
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
