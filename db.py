import base64
import io
from textwrap import dedent

import dash
from dash import Dash, dcc, html, dash_table, callback_context
from dash.dependencies import Input, Output, State

import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression

###############################################################################
# 1. Spec maps / helpers (mirrors PH_SPEC_MAP, VISC_SPEC_MAP from JS)
###############################################################################

PH_SPEC_MAP = {
    "SC206BH": {"lower": 5.0, "target": 6.0, "upper": 7.0},
    "SC300": {"lower": 5.0, "target": 6.0, "upper": 7.0},
    "SC300L30": {"lower": 5.0, "target": 6.2, "upper": 7.0},
    "SC38C": {"lower": 3.5, "target": 3.8, "upper": 4.1},
    "SC38PC": {"lower": 3.55, "target": 3.8, "upper": 4.0},
    "SC38S": {"lower": 3.5, "target": 3.8, "upper": 4.1},
    "SC42S": {"lower": 4.0, "target": 4.2, "upper": 4.5},
    "SC700W": {"lower": 5.0, "target": 6.5, "upper": 7.0},
    "SC800": {"lower": 5.5, "target": 6.0, "upper": 6.5},
    "SC800D": {"lower": 4.5, "target": 5.5, "upper": 6.5},
}

PH_SPEC_ALIASES = {
    "SC98": "SC98 Aqua"
}

VISC_SPEC_MAP = {
    "SC206 BH": {"lower": np.nan, "target": np.nan, "upper": np.nan},
    "SC300": {"lower": 50000, "target": 80000, "upper": 120000},
    "SC300L30": {"lower": 35000, "target": 50000, "upper": 160000},
    "SC38C": {"lower": 40000, "target": 75000, "upper": np.nan},
    "SC38PC": {"lower": 6000, "target": 9000, "upper": 14000},
    "SC38S": {"lower": 2000, "target": 8000, "upper": 14000},
    "SC42S": {"lower": 2500, "target": 4500, "upper": 9000},
    "SC700W": {"lower": 60000, "target": 115000, "upper": 170000},
    "SC800": {"lower": 6000, "target": 11000, "upper": 16000},
    "SC800D": {"lower": 2000, "target": 8000, "upper": 14000},
    "SC800DFLE": {"lower": 2000, "target": 8000, "upper": 14000},
    "SC800DHE": {"lower": 45000, "target": 95000, "upper": np.nan},
    "SC800DLS": {"lower": 15000, "target": np.nan, "upper": 40000},
    "SC800HE": {"lower": 40000, "target": 60000, "upper": 90000},
    "SC800LER": {"lower": 2000, "target": 8000, "upper": 14000},
    "SC800ME": {"lower": 12000, "target": 22000, "upper": 50000},
    "SC800MER": {"lower": 50000, "target": 85000, "upper": 125000},
    "SC800NE": {"lower": 5000, "target": 12000, "upper": 20000},
    "SC800NE 90370924 & 90370929": {"lower": 35000, "target": 55000, "upper": np.nan},
    "SC800WH": {"lower": 6000, "target": 11000, "upper": 16000},
    "SC800WHG": {"lower": 6000, "target": 11000, "upper": 16000},
    "SC800WHH 20191747": {"lower": 6000, "target": 9500, "upper": 13000},
    "SC800WHH rest": {"lower": 6000, "target": 11000, "upper": 16000},
    "SC88S": {"lower": 1000, "target": 5000, "upper": 15000},
    "SC98 Aqua": {"lower": 10000, "target": 33000, "upper": 45000},
    "SC9850": {"lower": 10000, "target": 33000, "upper": 40000},
    "SC98C15": {"lower": 30000, "target": 110000, "upper": 180000},
    "SC98L15": {"lower": 10000, "target": 30000, "upper": 80000},
    "SC98L30": {"lower": 10000, "target": 34000, "upper": 44000},
    "SC98L50": {"lower": 10000, "target": 28000, "upper": 35000},
    "SC99": {"lower": 80000, "target": 120000, "upper": 200000},
    "SC99C": {"lower": 40000, "target": 90000, "upper": np.nan},
    "SC99L": {"lower": 20000, "target": 45000, "upper": 70000},
    "SC99LC": {"lower": 50000, "target": 90000, "upper": 150000},
    "SC99MSC": {"lower": 80000, "target": 120000, "upper": 200000},
    "SC99RC": {"lower": 90000, "target": 200000, "upper": np.nan},
    "SC99SRC 21106609": {"lower": 100000, "target": 170000, "upper": 270000},
    "SC99SRC rest": {"lower": 100000, "target": 260000, "upper": 360000},
    "SC99U": {"lower": 30000, "target": 68000, "upper": 90000},
    "SC99UVCP": {"lower": 30000, "target": 80000, "upper": 110000},
}

VISC_SPEC_ALIASES = {
    "SC98": "SC98 Aqua"
}


def _norm_space(s):
    return " ".join(str(s).strip().split())


def chassis_of(full):
    """
    Recreate smartSplit/chassisOf logic:
    - chassis is first token
    - OR first two tokens if token2 is alphabetic (e.g., SC 800)
    """
    if not full:
        return ""

    toks = _norm_space(full).split(" ")

    if len(toks) == 1:
        return toks[0]

    # second token is alphabetic → treat "SC 800" as chassis
    if toks[1].isalpha():
        return " ".join(toks[:2])

    return toks[0]


def get_spec_for_formula(name, kind="ph"):
    """
    Supports:
    - exact formula match
    - alias mapping (SC98 → SC98 Aqua)
    - chassis match (first token(s))
    - "<chassis> rest"
    """
    if not name:
        return None

    name = str(name).strip()
    ch = chassis_of(name)

    if kind == "ph":
        spec_map = PH_SPEC_MAP
        alias_map = PH_SPEC_ALIASES
    else:
        spec_map = VISC_SPEC_MAP
        alias_map = VISC_SPEC_ALIASES

    # exact
    if name in spec_map:
        s = spec_map[name].copy()
        s["key"] = name
        s["rule"] = "exact"
        return s

    # alias
    if ch in alias_map:
        alias_name = alias_map[ch]
        if alias_name in spec_map:
            s = spec_map[alias_name].copy()
            s["key"] = alias_name
            s["rule"] = "alias"
            return s

    # chassis match
    if ch in spec_map:
        s = spec_map[ch].copy()
        s["key"] = ch
        s["rule"] = "chassis"
        return s

    # "<chassis> rest"
    rest_key = f"{ch} rest"
    if rest_key in spec_map:
        s = spec_map[rest_key].copy()
        s["key"] = rest_key
        s["rule"] = "rest"
        return s

    # fallback none
    return None


def parse_day(v):
    """convert TIME column to numeric day value."""
    if v is None:
        return None

    if isinstance(v, (int, float)) and np.isfinite(v):
        return float(v)

    s = str(v).strip()
    if s.lower().startswith("init"):
        return 0.0

    import re
    m = re.search(r"(-?\d+\.?\d*)", s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None

    return None

###############################################################################
# 2. Dash app layout
###############################################################################

app = Dash(
    __name__,
    suppress_callback_exceptions=True
)
app.title = "Stability Performance Dashboard"

# Hidden stores for RAW, COLOR, PACK mapping etc
app.layout = html.Div(
    style={
        "backgroundColor": "#1f2430",
        "color": "#e6e9f0",
        "fontFamily": (
            "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica,"
            " Arial, sans-serif"
        ),
        "minHeight": "100vh",
        "padding": "0 16px 40px",
    },
    children=[
        # ───────────────── HEADER BAR ─────────────────
        html.Div(
            style={
                "borderBottom": "1px solid #343c4f",
                "padding": "14px 0",
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "flexWrap": "wrap",
                "rowGap": "8px",
            },
            children=[
                html.Div(
                    [
                        html.Div(
                            "Stability Performance Dashboard",
                            style={"fontSize": "18px", "fontWeight": "600"},
                        ),
                        html.Div(
                            "Upload Excel → Pick Formulas → Filters → Explore",
                            style={
                                "fontSize": "12px",
                                "color": "#a3adbd",
                            },
                        ),
                    ]
                ),
                html.Div(
                    id="quick-stats-bar",
                    style={"display": "flex", "gap": "8px", "fontSize": "12px"},
                ),
            ],
        ),

        # Hidden data stores
        dcc.Store(id="store-raw"),
        dcc.Store(id="store-color"),
        dcc.Store(id="store-batchpack"),
        dcc.Store(id="store-formulas"),
        dcc.Store(id="store-conditions"),
        dcc.Store(id="store-packs"),
        dcc.Store(id="store-attributes"),

        # ───────────────── GRID: LEFT (sidebar) + RIGHT (content) ─────────────────
        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "320px 1fr",
                "gap": "16px",
                "minHeight": "calc(100vh - 80px)",
                "marginTop": "16px",
            },
            children=[

                # ================= LEFT SIDEBAR =================
                html.Div(
                    style={
                        "display": "grid",
                        "rowGap": "12px",
                        "position": "sticky",
                        "top": "16px",
                        "alignSelf": "start",
                        "height": "auto",
                    },
                    children=[

                        # ---- Upload Excel ----
                        html.Div(
                            style={
                                "backgroundColor": "#232a3b",
                                "border": "1px solid #343c4f",
                                "borderRadius": "8px",
                                "padding": "8px",
                                "maxHeight": "180px",
                                "overflowY": "auto",
                            },
                            children=[
                                html.Div(
                                    "Upload Excel file",
                                    style={"fontSize": "14px",
                                           "fontWeight": "600"},
                                ),
                                dcc.Upload(
                                    id="upload-data",
                                    children=html.Div(
                                        [
                                            "Drag and Drop or ",
                                            html.Span(
                                                "Select Files",
                                                style={
                                                    "textDecoration": "underline"
                                                },
                                            ),
                                        ],
                                        style={"fontSize": "12px",
                                               "color": "#a3adbd"},
                                    ),
                                    style={
                                        "marginTop": "8px",
                                        "padding": "12px",
                                        "borderWidth": "1px",
                                        "borderStyle": "dashed",
                                        "borderRadius": "8px",
                                        "borderColor": "#343c4f",
                                        "textAlign": "center",
                                        "cursor": "pointer",
                                    },
                                    multiple=True,
                                ),
                                html.Div(
                                    id="upload-status",
                                    style={
                                        "fontSize": "11px",
                                        "color": "#a3adbd",
                                        "marginTop": "6px",
                                    },
                                ),
                            ],
                        ),

                        # ---- Formula dropdown ----
                        html.Div(
                            style={
                                "backgroundColor": "#232a3b",
                                "border": "1px solid #343c4f",
                                "borderRadius": "12px",
                                "padding": "12px",
                            },
                            children=[
                                html.Div(
                                    style={
                                        "display": "flex",
                                        "justifyContent": "space-between",
                                        "alignItems": "flex-end",
                                    },
                                    children=[
                                        html.Div(
                                            [
                                                html.Div(
                                                    "Formula(s)",
                                                    style={
                                                        "fontSize": "14px",
                                                        "fontWeight": "600",
                                                    },
                                                ),
                                                html.Div(
                                                    "(Chassis & Formula no.)",
                                                    style={
                                                        "fontSize": "11px",
                                                        "color": "#a3adbd",
                                                    },
                                                ),
                                            ]
                                        ),
                                        html.Button(
                                            "Reset",
                                            id="btn-clear-formula",
                                            style={
                                                "fontSize": "11px",
                                                "padding": "4px 8px",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "8px",
                                                "background": "#f3f4f6",
                                                "color": "#374151",
                                                "cursor": "pointer",
                                            },
                                        ),
                                    ],
                                ),
                                dcc.Dropdown(
                                    id="dd-formulas",
                                    options=[],
                                    multi=False,
                                    placeholder="Select formula to analyze.",
                                    style={
                                        "marginTop": "8px",
                                        "backgroundColor": "#1f2430",
                                        "color": "#000000",
                                    },
                                ),
                                html.Div(
                                    id="formula-count-display",
                                    style={
                                        "fontSize": "10px",
                                        "color": "#a3adbd",
                                        "marginTop": "6px",
                                    },
                                ),
                            ],
                        ),
                    ],
                ),

                # ================= RIGHT MAIN CONTENT =================
                html.Div(
                    style={
                        "display": "flex",
                        "flexDirection": "column",
                        "height": "auto",
                    },
                    children=[

                        # ---- Tabs header ----
                        dcc.Tabs(
                            id="main-tabs",
                            value="tab-explore",
                            colors={
                                "border": "#343c4f",
                                "primary": "#7ea4ff",
                                "background": "#1f2430",
                            },
                            style={"marginBottom": "16px"},
                            children=[
                                dcc.Tab(
                                    label="Explore",
                                    value="tab-explore",
                                    style={
                                        "backgroundColor": "#1f2430",
                                        "color": "#e6e9f0",
                                        "padding": "6px 12px",
                                    },
                                    selected_style={
                                        "backgroundColor": "#232a3b",
                                        "color": "#7ea4ff",
                                        "padding": "6px 12px",
                                    },
                                ),
                                dcc.Tab(
                                    label="Regression",
                                    value="tab-reg",
                                    style={
                                        "backgroundColor": "#1f2430",
                                        "color": "#e6e9f0",
                                        "padding": "6px 12px",
                                    },
                                    selected_style={
                                        "backgroundColor": "#232a3b",
                                        "color": "#7ea4ff",
                                        "padding": "6px 12px",
                                    },
                                ),
                                dcc.Tab(
                                    label="LOO ANOVA",
                                    value="tab-similarity",
                                    style={
                                        "backgroundColor": "#1f2430",
                                        "color": "#e6e9f0",
                                        "padding": "6px 12px",
                                    },
                                    selected_style={
                                        "backgroundColor": "#232a3b",
                                        "color": "#7ea4ff",
                                        "padding": "6px 12px",
                                    },
                                ),
                            ],
                        ),
                        # ===================== EXPLORE TAB =====================
                        html.Div(
                            id="panel-explore",
                            children=[
                                # ---------- Filters Row: Condition / Pack / Attribute ----------
                                html.Div(
                                    style={
                                        "display": "grid",
                                        "gridTemplateColumns": "repeat(auto-fit,minmax(240px,1fr))",
                                        "gap": "16px",
                                    },
                                    children=[
                                        # --- Condition checklist ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "12px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={
                                                        "display": "flex",
                                                        "justifyContent": "space-between",
                                                        "alignItems": "flex-end",
                                                    },
                                                    children=[
                                                        html.Div(
                                                            "Condition",
                                                            style={"fontSize": "14px", "fontWeight": "600"},
                                                        ),
                                                        html.Button(
                                                            "Clear",
                                                            id="btn-clear-cond",
                                                            style={
                                                                "fontSize": "11px",
                                                                "padding": "4px 8px",
                                                                "border": "1px solid #343c4f",
                                                                "borderRadius": "8px",
                                                                "background": "#f3f4f6",
                                                                "color": "#374151",
                                                                "cursor": "pointer",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Checklist(
                                                    id="cond-checklist",
                                                    options=[],
                                                    value=[],
                                                    style={
                                                        "marginTop": "8px",
                                                        "backgroundColor": "#1f2430",
                                                        "border": "1px solid #343c4f",
                                                        "borderRadius": "8px",
                                                        "padding": "8px",
                                                        "maxHeight": "110px",
                                                        "overflowY": "auto",
                                                        "fontSize": "12px",
                                                    },
                                                ),
                                                html.Div(
                                                    id="cond-desc",
                                                    style={
                                                        "marginTop": "8px",
                                                        "fontSize": "12px",
                                                        "backgroundColor": "#1f2430",
                                                        "border": "1px solid #343c4f",
                                                        "borderRadius": "8px",
                                                        "padding": "8px",
                                                        "color": "#e6e9f0",
                                                    },
                                                    children="Select a condition to see its description here.",
                                                ),
                                            ],
                                        ),

                                        # --- Pack checklist (Study ID) ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "12px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={
                                                        "display": "flex",
                                                        "justifyContent": "space-between",
                                                        "alignItems": "flex-end",
                                                    },
                                                    children=[
                                                        html.Div(
                                                            html.Div(
                                                                "Pack Type (Study ID)",
                                                                style={"fontSize": "14px", "fontWeight": "600"},
                                                            ),
                                                        ),
                                                        html.Button(
                                                            "Clear",
                                                            id="btn-clear-pack",
                                                            style={
                                                                "fontSize": "11px",
                                                                "padding": "4px 8px",
                                                                "border": "1px solid #343c4f",
                                                                "borderRadius": "8px",
                                                                "background": "#f3f4f6",
                                                                "color": "#374151",
                                                                "cursor": "pointer",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Checklist(
                                                    id="pack-checklist",
                                                    options=[],
                                                    value=[],
                                                    style={
                                                        "marginTop": "8px",
                                                        "backgroundColor": "#1f2430",
                                                        "border": "1px solid #343c4f",
                                                        "borderRadius": "8px",
                                                        "padding": "8px",
                                                        "maxHeight": "110px",
                                                        "overflowY": "auto",
                                                        "fontSize": "12px",
                                                    },
                                                ),
                                                html.Div(
                                                    "Pick ≥1 condition to enable this.",
                                                    id="pack-hint",
                                                    style={"fontSize": "10px", "color": "#9ca3af", "marginTop": "6px"},
                                                ),
                                            ],
                                        ),

                                        # --- Attribute dropdown ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "12px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={
                                                        "display": "flex",
                                                        "justifyContent": "space-between",
                                                        "alignItems": "flex-end",
                                                    },
                                                    children=[
                                                        html.Div(
                                                            "Attribute",
                                                            style={"fontSize": "14px", "fontWeight": "600"},
                                                        ),
                                                        html.Button(
                                                            "Clear",
                                                            id="btn-clear-attr",
                                                            style={
                                                                "fontSize": "11px",
                                                                "padding": "4px 8px",
                                                                "border": "1px solid #343c4f",
                                                                "borderRadius": "8px",
                                                                "background": "#f3f4f6",
                                                                "color": "#000000",
                                                                "cursor": "pointer",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Dropdown(
                                                    id="dd-attr",
                                                    options=[],
                                                    value=[],
                                                    multi=True,
                                                    placeholder="Select attribute(s)...",
                                                    style={
                                                        "marginTop": "8px",
                                                        "backgroundColor": "#1f2430",
                                                        "color": "#000000",
                                                    },
                                                ),
                                            ],
                                        ),
                                    ],
                                ),

                                # ---------- Trend Cards (pH / Viscosity / Odor) ----------
                                html.Div(
                                    style={
                                        "display": "grid",
                                        "gridTemplateColumns": "1fr",
                                        "rowGap": "16px",
                                        "marginTop": "8px",
                                    },
                                    children=[
                                        # --- pH plot card ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "16px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={"display": "flex", "flexWrap": "wrap", "rowGap": "4px"},
                                                    children=[
                                                        html.Div(
                                                            "pH Trend",
                                                            style={
                                                                "fontSize": "14px",
                                                                "fontWeight": "600",
                                                                "color": "#a3adbd",
                                                            },
                                                        ),
                                                        html.Div(
                                                            id="ph-spec-text",
                                                            style={
                                                                "fontSize": "12px",
                                                                "color": "#6b7280",
                                                                "marginLeft": "8px",
                                                            },
                                                        ),
                                                        html.Div(
                                                            id="ph-warn-text",
                                                            style={
                                                                "fontSize": "12px",
                                                                "fontWeight": "600",
                                                                "color": "#b91c1c",
                                                                "marginLeft": "8px",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Graph(id="plot-ph", style={"height": "360px"}),
                                            ],
                                        ),

                                        # --- Viscosity plot card ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "16px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={"display": "flex", "flexWrap": "wrap", "rowGap": "4px"},
                                                    children=[
                                                        html.Div(
                                                            "Viscosity Trend",
                                                            style={
                                                                "fontSize": "14px",
                                                                "fontWeight": "600",
                                                                "color": "#a3adbd",
                                                            },
                                                        ),
                                                        html.Div(
                                                            id="visc-spec-text",
                                                            style={
                                                                "fontSize": "12px",
                                                                "color": "#6b7280",
                                                                "marginLeft": "8px",
                                                            },
                                                        ),
                                                        html.Div(
                                                            id="visc-warn-text",
                                                            style={
                                                                "fontSize": "12px",
                                                                "fontWeight": "600",
                                                                "color": "#b91c1c",
                                                                "marginLeft": "8px",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Graph(id="plot-visc", style={"height": "360px"}),
                                            ],
                                        ),

                                        # --- Odor Grade plot card ---
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "16px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={"display": "flex", "flexWrap": "wrap", "rowGap": "4px"},
                                                    children=[
                                                        html.Div(
                                                            "Odor Grade Trend",
                                                            style={
                                                                "fontSize": "14px",
                                                                "fontWeight": "600",
                                                                "color": "#a3adbd",
                                                            },
                                                        ),
                                                        html.Div(
                                                            id="odor-warn-text",
                                                            style={
                                                                "fontSize": "12px",
                                                                "fontWeight": "600",
                                                                "color": "#b91c1c",
                                                                "marginLeft": "8px",
                                                            },
                                                        ),
                                                    ],
                                                ),
                                                dcc.Graph(id="plot-odor", style={"height": "360px"}),
                                            ],
                                        ),
                                    ],
                                ),

                                # ---------- Failure card ----------
                                html.Div(
                                    id="failures-card",
                                    style={
                                        "display": "none",
                                        "backgroundColor": "#232a3b",
                                        "border": "1px solid #343c4f",
                                        "borderRadius": "16px",
                                        "padding": "12px",
                                    },
                                    children=[
                                        html.Div(
                                            "FAILURES",
                                            style={
                                                "fontSize": "14px",
                                                "fontWeight": "600",
                                                "color": "#a3adbd",
                                                "marginBottom": "8px",
                                            },
                                        ),
                                        html.Div(
                                            id="failures-list",
                                            style={"color": "#b91c1c", "fontWeight": "600", "fontSize": "13px"},
                                        ),
                                    ],
                                ),

                                # ---------- Odor & Appearance comments ----------
                                html.Div(
                                    style={
                                        "marginTop": "16px",
                                        "display": "grid",
                                        "gridTemplateColumns": "repeat(auto-fit,minmax(240px,1fr))",
                                        "gap": "16px",
                                    },
                                    children=[
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "16px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    "Odor Comments",
                                                    style={
                                                        "fontSize": "14px",
                                                        "fontWeight": "600",
                                                        "color": "#a3adbd",
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                html.Div(
                                                    id="odor-comments",
                                                    style={
                                                        "fontSize": "13px",
                                                        "lineHeight": "1.4",
                                                        "whiteSpace": "pre-wrap",
                                                    },
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            style={
                                                "backgroundColor": "#232a3b",
                                                "border": "1px solid #343c4f",
                                                "borderRadius": "16px",
                                                "padding": "12px",
                                            },
                                            children=[
                                                html.Div(
                                                    "Appearance Comments",
                                                    style={
                                                        "fontSize": "14px",
                                                        "fontWeight": "600",
                                                        "color": "#a3adbd",
                                                        "marginBottom": "8px",
                                                    },
                                                ),
                                                html.Div(
                                                    id="appearance-comments",
                                                    style={
                                                        "fontSize": "13px",
                                                        "lineHeight": "1.4",
                                                        "whiteSpace": "pre-wrap",
                                                    },
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        # ===================== REGRESSION TAB =====================
                        html.Div(
                            id="panel-reg",
                            style={"display": "none"},
                            children=[
                                html.Div(
                                    style={
                                        "backgroundColor": "#232a3b",
                                        "border": "1px solid #343c4f",
                                        "borderRadius": "16px",
                                        "padding": "12px",
                                    },
                                    children=[
                                        html.Div(
                                            "Linear Regression",
                                            style={
                                                "marginTop": "16px",
                                                "fontSize": "14px",
                                                "fontWeight": "600",
                                                "color": "#a3adbd",
                                            },
                                        ),
                                        html.Div(
                                            style={
                                                "display": "flex",
                                                "flexWrap": "wrap",
                                                "gap": "12px",
                                                "alignItems": "flex-end",
                                            },
                                            children=[
                                                html.Div(
                                                    children=[
                                                        html.Label(
                                                            "Attribute (Y):",
                                                            style={
                                                                "fontSize": "12px",
                                                                "color": "#ffffff",
                                                            },
                                                        ),
                                                        dcc.Dropdown(
                                                            id="reg-y",
                                                            options=[],
                                                            value=None,
                                                            placeholder="Select Attribute",
                                                            style={
                                                                "minWidth": "160px",
                                                                "backgroundColor": "#1f2430",
                                                                "color": "#000000",
                                                            },
                                                        ),
                                                    ]
                                                ),
                                                html.Div(
                                                    children=[
                                                        html.Label(
                                                            "Predictor (X):",
                                                            style={
                                                                "fontSize": "12px",
                                                                "color": "#FFFFFF",
                                                            },
                                                        ),
                                                        html.Div(
                                                            "Day",
                                                            id="reg-x",
                                                            style={
                                                                "minWidth": "160px",
                                                                "padding": "6px 8px",
                                                                "border": "1px solid #343c4f",
                                                                "borderRadius": "6px",
                                                                "backgroundColor": "#000000",
                                                                "color": "#e6e9f0",
                                                                "fontSize": "12px",
                                                            },
                                                        ),
                                                    ]
                                                ),
                                                html.Button(
                                                    "Run Regression",
                                                    id="btn-run-reg",
                                                    style={
                                                        "fontSize": "11px",
                                                        "padding": "6px 8px",
                                                        "border": "1px solid #343c4f",
                                                        "borderRadius": "8px",
                                                        "background": "#f3f4f6",
                                                        "color": "#374151",
                                                        "cursor": "pointer",
                                                        "height": "32px",
                                                    },
                                                ),
                                            ],
                                        ),
                                        dcc.Graph(
                                            id="reg-plot",
                                            style={"height": "360px", "marginTop": "12px"},
                                        ),
                                        html.Div(
                                            id="reg-stats",
                                            style={
                                                "fontSize": "12px",
                                                "color": "#a3adbd",
                                                "marginTop": "8px",
                                            },
                                        ),
                                    ],
                                ),
                            ],
                        ),

                        # ===================== LOO ANOVA TAB =====================
                        html.Div(
                            id="panel-loo",
                            style={"display": "none"},
                            children=[
                                html.Div(
                                    style={
                                        "display": "grid",
                                        "gridTemplateColumns": "3fr 1fr",
                                        "columnGap": "24px",
                                        "padding": "16px",
                                    },
                                    children=[
                                        # LEFT PANEL (controls + results)
                                        html.Div(
                                            children=[
                                                html.H3(
                                                    "Leave-One-Out ANOVA",
                                                    style={"color": "#a3adbd"},
                                                ),
                                                html.Label(
                                                    "Select additional formulas for comparison:",
                                                    style={"color": "#e6e9f0"},
                                                ),
                                                dcc.Dropdown(
                                                    id="dd-formulas-loo",
                                                    multi=True,
                                                    placeholder="Select multiple formulas...",
                                                    style={
                                                        "backgroundColor": "#1f2430",
                                                        "color": "#000000",
                                                        "marginBottom": "12px",
                                                    },
                                                ),
                                                html.Div(
                                                    [
                                                        html.Button(
                                                            "Run ANOVA",
                                                            id="btn-run-loo",
                                                            n_clicks=0,
                                                            style={
                                                                "padding": "6px 12px",
                                                                "borderRadius": "6px",
                                                                "border": "1px solid #343c4f",
                                                                "background": "#f3f4f6",
                                                                "cursor": "pointer",
                                                                "fontSize": "12px",
                                                                "marginRight": "8px",
                                                            },
                                                        ),
                                                        dcc.Input(
                                                            id="search-loo",
                                                            type="text",
                                                            placeholder="Filter by chassis or attribute...",
                                                            debounce=True,
                                                            style={
                                                                "width": "280px",
                                                                "padding": "4px 6px",
                                                                "borderRadius": "6px",
                                                                "border": "1px solid #343c4f",
                                                                "backgroundColor": "#1f2430",
                                                                "color": "#e6e9f0",
                                                                "fontSize": "12px",
                                                            },
                                                        ),
                                                    ],
                                                    style={"marginBottom": "20px"},
                                                ),
                                                html.Div(
                                                    id="loo-results",
                                                    style={
                                                        "display": "flex",
                                                        "flexDirection": "column",
                                                        "rowGap": "32px",
                                                    },
                                                ),
                                            ],
                                        ),

                                        # RIGHT PANEL (legend)
                                        html.Div(
                                            children=[
                                                html.H4(
                                                    "LOO ANOVA – Legend",
                                                    style={"color": "#a3adbd"},
                                                ),
                                                html.P(
                                                    """
Leave-One-Out (LOO) ANOVA tests whether each formula’s measurements
significantly differ from the group mean of all other formulas on the same chassis.

Columns:
- Formula: Formula being evaluated.
- Attribute: Test variable (e.g., pH, viscosity, odor).
- F-statistic: Variance ratio.
- p-value: Probability difference happens by chance.
- q-value: Adjusted p-value (Benjamini–Hochberg).
- Flag: “Significant” if q < 0.05.
                                                    """,
                                                    style={
                                                        "color": "#e6e9f0",
                                                        "whiteSpace": "pre-wrap",
                                                        "fontSize": "12px",
                                                    },
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ],
)
###############################################################################
# 3. Parsing uploaded Excel → build RAW / RAW_COLOR / lists
###############################################################################

def sheet_to_df(file_bytes):
    """Read all sheets from uploaded Excel file into list of (name, df)."""
    wb = pd.ExcelFile(io.BytesIO(file_bytes))
    out = []
    for name in wb.sheet_names:
        df = wb.parse(name).copy()
        out.append((name, df))
    return out


def normalize_columns(df: pd.DataFrame):
    """Lowercase stripped col names for matching, but keep original df too."""
    colmap = {c: str(c).strip().lower() for c in df.columns}
    return colmap


def extract_raw_tables(sheets):
    """
    Recreate RAW / RAW_COLOR / PACK_INDEX / BATCH_TO_STUDY ideas:
    - RAW rows: rows that have 'chassis and formula numbers', 'attribute', 'value'
    - COLOR rows: if sheet looks like color table (has 'attribute' like 'color a/b/l')
    - PACK_INDEX: map batch -> pack type
    - BATCH_TO_STUDY is roughly study id by batch; we'll store inside pack label later.
    """
    RAW_rows = []
    COLOR_rows = []
    batch_to_pack = {}

    for (name, df) in sheets:
        if df.empty:
            continue

        # attempt to standardize column access
        lowmap = normalize_columns(df)
        inv_lowmap = {v: k for k, v in lowmap.items()}  # (kept for parity)

        def pick(cols):
            for want in cols:
                for k, lk in lowmap.items():
                    if lk == want:
                        return k
            return None

        # Detect RAW-like table
        col_formula = pick([
            "chassis and formula numbers",
            "chassis & formula numbers",
            "chassis and formula",
            "chassis and formula number",
            "chassis and formula no",
            "chassis & formula",
        ])
        col_attr = pick(["attribute"])
        col_val = pick(["value"])

        if col_formula and col_attr and col_val:
            # We'll also try to pull condition, batch number, pack type, time period
            col_cond = pick(["condition", "storage condition", "test condition", "cond"])
            col_batch = pick([
                "batch number", "batch no", "batch", "batch id", "batch no.", "bno", "batch#", "b#",
            ])
            col_pack = pick(["pack type", "pack", "pack type (study id)"])
            col_time = pick(["time period", "time", "day", "period", "timepoint", "time point",
                             "time_point", "time (day)"])
            col_comment = pick(["comments", "comment", "appearance comments",
                                "odor comments", "odour comments"])

            for _, r in df.iterrows():
                RAW_rows.append({
                    "FORMULA": str(r.get(col_formula, "")).strip(),
                    "ATTRIBUTE": str(r.get(col_attr, "")).strip(),
                    "VALUE": r.get(col_val, ""),
                    "CONDITION": str(r.get(col_cond, "")).strip() if col_cond else "",
                    "BATCH": str(r.get(col_batch, "")).strip() if col_batch else "",
                    "PACK": str(r.get(col_pack, "")).strip() if col_pack else "",
                    "TIME": r.get(col_time, "") if col_time else "",
                    "COMMENT": str(r.get(col_comment, "")).strip() if col_comment else "",
                })

                # collect batch -> pack mapping for later
                if col_batch and col_pack:
                    b = str(r.get(col_batch, "")).strip()
                    p = str(r.get(col_pack, "")).strip()
                    if b and p and b not in batch_to_pack:
                        batch_to_pack[b] = p

        # Detect COLOR-like sheet
        looks_color = any(
            "color" in c.lower() or "colour" in c.lower()
            for c in df.columns
        )
        if looks_color:
            col_formula2 = pick([
                "chassis and formula numbers", "chassis and formula", "formula", "chassis"
            ])
            col_time2 = pick(["time period", "time", "day", "period"])
            col_attr2 = pick(["attribute", "color attribute", "colour attribute"])
            col_val2 = pick(["value", "reading", "result", "color value", "colour value"])
            col_cond2 = pick(["condition", "storage condition", "test condition", "cond"])
            col_batch2 = pick(["batch number", "batch", "batch id", "batch no", "batch no.", "bno", "batch#", "b#"])

            if col_formula2 and col_attr2 and col_val2:
                for _, r in df.iterrows():
                    COLOR_rows.append({
                        "FORMULA": str(r.get(col_formula2, "")).strip(),
                        "TIME": r.get(col_time2, "") if col_time2 else "",
                        "ATTRIBUTE": str(r.get(col_attr2, "")).strip(),
                        "VALUE": r.get(col_val2, ""),
                        "CONDITION": str(r.get(col_cond2, "")).strip() if col_cond2 else "",
                        "BATCH": str(r.get(col_batch2, "")).strip() if col_batch2 else "",
                    })

    # Convert to DataFrame
    RAW_df = pd.DataFrame(RAW_rows)
    COLOR_df = pd.DataFrame(COLOR_rows)

    # Clean trailing NBSP etc from FORMULA
    if "FORMULA" in RAW_df.columns:
        RAW_df["FORMULA"] = RAW_df["FORMULA"].str.replace(r"[\s\u00A0]+$", "", regex=True)
    if "FORMULA" in COLOR_df.columns:
        COLOR_df["FORMULA"] = COLOR_df["FORMULA"].str.replace(r"[\s\u00A0]+$", "", regex=True)

    return RAW_df, COLOR_df, batch_to_pack


def build_dropdown_lists(raw_df):
    if raw_df is None or raw_df.empty:
        return [], [], [], []
    if isinstance(raw_df, list):
        raw_df = pd.DataFrame(raw_df)

    def clean_list(series):
        return sorted(
            v
            for v in series.dropna().unique().tolist()
            if str(v).strip().lower() not in ("", "nan", "none")
        )

    formulas = clean_list(raw_df["FORMULA"])
    conditions = clean_list(raw_df["CONDITION"])
    packs = clean_list(raw_df["PACK"]) if "PACK" in raw_df.columns else []
    attrs = clean_list(raw_df["ATTRIBUTE"])
    return formulas, conditions, packs, attrs


@app.callback(
    Output("store-raw", "data"),
    Output("store-color", "data"),
    Output("store-batchpack", "data"),
    Output("store-formulas", "data"),
    Output("store-conditions", "data"),
    Output("store-packs", "data"),
    Output("store-attributes", "data"),
    Output("upload-status", "children"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def handle_upload(list_of_contents, list_of_names):
    from openpyxl import Workbook  # noqa: F401  (kept to mirror original)

    """When user uploads 1+ Excel files, we parse them all and combine."""
    if not list_of_contents:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            "No file.",
        )

    all_raw = []
    all_color = []
    batchpack_map = {}

    for content_str, fname in zip(list_of_contents, list_of_names):
        # "data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,AAAA..."
        header, b64data = content_str.split(",", 1)
        file_bytes = base64.b64decode(b64data)

        sheets = sheet_to_df(file_bytes)
        RAW_df, COLOR_df, bp = extract_raw_tables(sheets)

        if not RAW_df.empty:
            all_raw.append(RAW_df)
        if not COLOR_df.empty:
            all_color.append(COLOR_df)

        for b, p in bp.items():
            if b not in batchpack_map:
                batchpack_map[b] = p

    if all_raw:
        RAW_big = pd.concat(all_raw, ignore_index=True)
    else:
        RAW_big = pd.DataFrame(columns=["FORMULA", "ATTRIBUTE", "VALUE", "CONDITION", "BATCH", "PACK", "TIME", "COMMENT"])

    if all_color:
        COLOR_big = pd.concat(all_color, ignore_index=True)
    else:
        COLOR_big = pd.DataFrame(columns=["FORMULA", "TIME", "ATTRIBUTE", "VALUE", "CONDITION", "BATCH"])

    formulas, conditions, packs, attrs = build_dropdown_lists(RAW_big)
    status = f"Loaded {len(list_of_names)} file(s)."

    return (
        RAW_big.to_dict("records"),
        COLOR_big.to_dict("records"),
        batchpack_map,
        formulas,
        conditions,
        packs,
        attrs,
        status,
    )


###############################################################################
# 4. Sync dropdown / checklist options after upload or reset buttons
###############################################################################

@app.callback(
    Output("dd-formulas", "options"),
    Output("cond-checklist", "options"),
    Output("pack-checklist", "options"),
    Output("dd-attr", "options"),

    # NEW (for LOO ANOVA dropdown)
    Output("dd-formulas-loo", "options"),
    Output("dd-formulas-loo", "value"),

    Output("dd-formulas", "value"),
    Output("cond-checklist", "value"),
    Output("pack-checklist", "value"),
    Output("dd-attr", "value"),

    Input("store-formulas", "data"),
    Input("store-conditions", "data"),
    Input("store-packs", "data"),
    Input("store-attributes", "data"),
    Input("btn-clear-formula", "n_clicks"),
    Input("btn-clear-cond", "n_clicks"),
    Input("btn-clear-pack", "n_clicks"),
    Input("btn-clear-attr", "n_clicks"),
    prevent_initial_call=True,
)
def refresh_filter_options(formulas, conditions, packs, attrs,
                           clear_f, clear_c, clear_p, clear_a):

    f_opts = [{"label": f, "value": f} for f in (formulas or [])]
    c_opts = [{"label": c, "value": c} for c in (conditions or [])]
    p_opts = [{"label": p, "value": p} for p in (packs or [])]
    a_opts = [{"label": a, "value": a} for a in (attrs or [])]

    # NEW — populate LOO formulas
    loo_opts = [{"label": f, "value": f} for f in (formulas or [])]

    trigger = callback_context.triggered[0]["prop_id"]

    formulas_val = [] if "btn-clear-formula" in trigger else dash.no_update
    cond_val = [] if "btn-clear-cond" in trigger else dash.no_update
    pack_val = [] if "btn-clear-pack" in trigger else dash.no_update
    attr_val = [] if "btn-clear-attr" in trigger else dash.no_update

    # NEW — default LOO values = none
    loo_val = [] if "btn-clear-formula" in trigger else dash.no_update

    return (
        f_opts,
        c_opts,
        p_opts,
        a_opts,
        loo_opts,   # NEW
        loo_val,    # NEW
        formulas_val,
        cond_val,
        pack_val,
        attr_val,
    )

    trigger = [p["prop_id"] for p in callback_context.triggered][0]

    f_opts = [{"label": f, "value": f} for f in (formulas or [])]
    c_opts = [{"label": c, "value": c} for c in (conditions or [])]
    p_opts = [{"label": p, "value": p} for p in (packs or [])]
    a_opts = [{"label": a, "value": a} for a in (attrs or [])]

    formulas_val = [] if "btn-clear-formula" in trigger else dash.no_update
    cond_val = [] if "btn-clear-cond" in trigger else dash.no_update
    pack_val = [] if "btn-clear-pack" in trigger else dash.no_update
    attr_val = [] if "btn-clear-attr" in trigger else dash.no_update

    return (
        f_opts,
        c_opts,
        p_opts,
        a_opts,
        formulas_val,
        cond_val,
        pack_val,
        attr_val,
    )


###############################################################################
# 5. Core filtering logic & derived warnings, comments, plots
###############################################################################

def filter_rows(raw_list, sel_formulas, sel_conditions, sel_packs):
    if isinstance(sel_formulas, str):
        sel_formulas = [sel_formulas]

    if not raw_list:
        return pd.DataFrame(columns=["FORMULA", "ATTRIBUTE", "VALUE", "CONDITION", "BATCH", "PACK", "TIME", "COMMENT"])

    df = pd.DataFrame(raw_list)

    if sel_formulas:
        df = df[df["FORMULA"].isin(sel_formulas)]
    if sel_conditions:
        df = df[df["CONDITION"].isin(sel_conditions)]
    if sel_packs:
        df = df[df["PACK"].isin(sel_packs)]

    return df.copy()


def build_failure_sets(df):
    """
    Mirror buildFailFlags() + currentCombosFromSelections() in JS:
    Odor Final FAIL, Appearance FAIL → used to populate failure card.
    We'll create keys: (FORMULA, CONDITION, BATCH)
    """
    odor_fail_keys = set()
    appear_fail_keys = set()

    for _, r in df.iterrows():
        att = str(r.get("ATTRIBUTE", "")).strip().lower()
        val = str(r.get("VALUE", "")).strip().lower()
        if val != "fail":
            continue

        key = (r.get("FORMULA", ""), r.get("CONDITION", ""), r.get("BATCH", ""))

        if "odor final" in att or "odour final" in att:
            odor_fail_keys.add(key)
        if "appearance" == att:
            appear_fail_keys.add(key)

    return odor_fail_keys, appear_fail_keys


def extract_numeric_series(df, attr_aliases):
    """
    Pull numeric (TIME, VALUE) for rows whose ATTRIBUTE matches any in attr_aliases.
    Returns dict of { legend_label: DataFrame[DAY, VAL_NUM] }.
    """
    if df.empty:
        return {}

    df["_attr_norm"] = df["ATTRIBUTE"].str.lower().str.strip()
    wanted = [a.lower() for a in attr_aliases]
    sub = df[df["_attr_norm"].isin(wanted)].copy()
    if sub.empty:
        return {}

    sub["DAY"] = sub["TIME"].apply(parse_day)

    def to_num(x):
        if pd.isna(x):
            return np.nan
        try:
            return float(str(x).replace(",", ""))
        except Exception:
            return np.nan

    sub["VAL_NUM"] = sub["VALUE"].apply(to_num)

    sub["LEGEND"] = (
        sub["FORMULA"].astype(str).str.strip()
        + " | "
        + sub["CONDITION"].astype(str).str.strip()
        + " | "
        + sub["PACK"].astype(str).str.strip()
    )

    traces = {}
    for key, grp in sub.groupby("LEGEND"):
        traces[key] = grp[["DAY", "VAL_NUM"]].dropna().sort_values("DAY")

    return traces


def compute_y_range(values_list, band_lower, band_upper):
    vals = []
    for series in values_list:
        vals.extend(series["VAL_NUM"].tolist())

    vals = [v for v in vals if np.isfinite(v)]

    if band_lower is not None and np.isfinite(band_lower):
        vals.append(band_lower)
    if band_upper is not None and np.isfinite(band_upper):
        vals.append(band_upper)

    if not vals:
        return (0, 1)

    lo = min(vals)
    hi = max(vals)
    span = max(0.1, hi - lo)
    pad = 0.1 * span
    lo2 = max(0, lo - pad)  # don't go below 0
    hi2 = hi + pad
    return (lo2, hi2)


def build_band_shapes(lower, upper):
    """
    Dash/Plotly shape list similar to bandShapes() in JS:
    - green band in range
    - red outside
    """
    shapes = []
    if lower is None and upper is None:
        return shapes

    low_v = lower if (lower is not None and np.isfinite(lower)) else None
    up_v = upper if (upper is not None and np.isfinite(upper)) else None

    # "in-range" = green
    if low_v is not None and up_v is not None:
        shapes.append(dict(
            type="rect",
            xref="paper",
            yref="y",
            x0=0,
            x1=1,
            y0=low_v,
            y1=up_v,
            fillcolor="rgba(0,255,0,0.12)",
            line={"width": 0},
            layer="below",
        ))
        # red below
        shapes.append(dict(
            type="rect",
            xref="paper",
            yref="y",
            x0=0,
            x1=1,
            y0=0,
            y1=low_v,
            fillcolor="rgba(255,0,0,0.15)",
            line={"width": 0},
            layer="below",
        ))
        # red above
        shapes.append(dict(
            type="rect",
            xref="paper",
            yref="y",
            x0=0,
            x1=1,
            y0=up_v,
            y1=up_v + (up_v - low_v) * 4,
            fillcolor="rgba(255,0,0,0.15)",
            line={"width": 0},
            layer="below",
        ))
    else:
        # only lower known
        if low_v is not None:
            shapes.append(dict(
                type="line",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=low_v,
                y1=low_v,
                line={"width": 2, "dash": "dot", "color": "#ff6b6b"},
            ))
        # only upper known
        if up_v is not None:
            shapes.append(dict(
                type="line",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=up_v,
                y1=up_v,
                line={"width": 2, "dash": "dot", "color": "#ff6b6b"},
            ))

    return shapes


def any_out_of_range(vals, lower, upper):
    if vals is None:
        return False
    bad = False
    for v in vals:
        if not np.isfinite(v):
            continue
        if lower is not None and np.isfinite(lower) and v < lower:
            bad = True
        if upper is not None and np.isfinite(upper) and v > upper:
            bad = True
    return bad


def summarize_comments(df, attr_keyword_list):
    """
    Build text blocks for Odor Comments / Appearance Comments.
    We look for rows where ATTRIBUTE contains any in attr_keyword_list and then
    take the text from COMMENT, falling back to VALUE if COMMENT is empty.
    """
    if df.empty:
        return ""

    out_lines = []
    seen = set()

    for _, r in df.iterrows():
        att = str(r.get("ATTRIBUTE", "")).lower()
        if not any(k in att for k in attr_keyword_list):
            continue

        raw = r.get("COMMENT", None)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raw = r.get("VALUE", "")

        cmt = str(raw).strip()
        if not cmt:
            continue

        stamp = f"[{r.get('FORMULA', '')}, {r.get('CONDITION', '')}, {r.get('PACK', '')}, {r.get('TIME', '')}]"
        line = f"{stamp} {cmt}"
        if line not in seen:
            seen.add(line)
            out_lines.append(line)

    return "\n".join(out_lines) if out_lines else "No comments for current filters."


# (The original had a second summarize_comments redefinition; keeping it here for parity.)
def summarize_comments(df, attr_keyword_list):  # noqa: F811
    """
    Build text blocks for Odor Comments / Appearance Comments.
    We'll collect COMMENT cells where ATTRIBUTE ~ 'odor', 'appearance', etc.
    """
    if df.empty:
        return ""

    out_lines = []
    for _, r in df.iterrows():
        att = str(r.get("ATTRIBUTE", "")).lower()
        if any(k in att for k in attr_keyword_list):
            cmt = str(r.get("COMMENT", "")).strip()
            if cmt:
                stamp = f"[{r.get('FORMULA', '')}, {r.get('CONDITION', '')}, {r.get('PACK', '')}, {r.get('TIME', '')}]"
                out_lines.append(f"{stamp} {cmt}")

    return "\n".join(sorted(set(out_lines)))


@app.callback(
    Output("plot-ph", "figure"),
    Output("plot-visc", "figure"),
    Output("plot-odor", "figure"),
    Output("ph-spec-text", "children"),
    Output("ph-warn-text", "children"),
    Output("visc-spec-text", "children"),
    Output("visc-warn-text", "children"),
    Output("odor-warn-text", "children"),
    Output("failures-card", "style"),
    Output("failures-list", "children"),
    Output("odor-comments", "children"),
    Output("appearance-comments", "children"),
    Output("formula-count-display", "children"),
    Input("store-raw", "data"),
    Input("dd-formulas", "value"),
    Input("cond-checklist", "value"),
    Input("pack-checklist", "value"),
)
def update_plots(raw_data, sel_formulas, sel_conditions, sel_packs):
    if raw_data is None:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            paper_bgcolor="#232a3b",
            plot_bgcolor="#232a3b",
            font={"color": "#e6e9f0"},
            xaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            yaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            margin=dict(l=60, r=20, t=30, b=60),
        )
        return (
            empty_fig, empty_fig, empty_fig,
            "", "", "", "", "",
            {"display": "none"}, "",
            "", "", "",
        )

    sel_formulas = sel_formulas or []
    sel_conditions = sel_conditions or []
    sel_packs = sel_packs or []

    # If no formula selected → return empty figs
    if not sel_formulas:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            paper_bgcolor="#232a3b",
            plot_bgcolor="#232a3b",
            font={"color": "#e6e9f0"},
            xaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            yaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            margin=dict(l=60, r=20, t=30, b=60),
        )
        return (
            empty_fig, empty_fig, empty_fig,
            "", "", "", "", "",
            {"display": "none"}, "",
            "", "", "",
        )

    df_filt = filter_rows(raw_data, sel_formulas, sel_conditions, sel_packs)

    # Failures card
    odor_fail_keys, appear_fail_keys = build_failure_sets(df_filt)
    failure_items = []
    if odor_fail_keys:
        failure_items.append("Odor Final: FAILURES.")
    if appear_fail_keys:
        failure_items.append("Appearance: FAILURES.")
    fail_style = {"display": "block"} if failure_items else {"display": "none"}
    failure_list_html = html.Ul(
        [html.Li(item, style={"color": "#b91c1c", "fontWeight": "600"}) for item in failure_items],
        style={"margin": "0", "paddingLeft": "18px", "fontSize": "13px"},
    )

    # pH traces
    ph_alias = ["ph", "pH"]
    ph_traces = extract_numeric_series(df_filt, ph_alias)

    ph_spec_text = ""
    ph_warn_text = ""
    ph_band_lower = None
    ph_band_upper = None
    ph_target = None

    if sel_formulas:
        chassis_list = [chassis_of(f) for f in sel_formulas]
        if len(set(chassis_list)) == 1:
            ch = chassis_list[0]
            spec = get_spec_for_formula(ch, "ph")
            if spec:
                ph_band_lower = spec.get("lower", None)
                ph_band_upper = spec.get("upper", None)
                ph_target = spec.get("target", None)
                if np.isfinite(ph_target):
                    ph_spec_text = f"target pH: {ph_target} (range: {ph_band_lower}–{ph_band_upper})"
                else:
                    ph_spec_text = f"range: {ph_band_lower}–{ph_band_upper}"

    all_ph_vals = []
    for df_line in ph_traces.values():
        all_ph_vals += df_line["VAL_NUM"].tolist()
    if any_out_of_range(all_ph_vals, ph_band_lower, ph_band_upper):
        ph_warn_text = "⚠ Failures"

    ph_fig = go.Figure()
    ph_fig.update_layout(shapes=build_band_shapes(ph_band_lower, ph_band_upper))
    for legend, series in ph_traces.items():
        ph_fig.add_trace(go.Scatter(
            x=series["DAY"], y=series["VAL_NUM"],
            mode="lines+markers",
            name=legend,
        ))
    ylo, yhi = compute_y_range(list(ph_traces.values()), ph_band_lower, ph_band_upper)
    ph_fig.update_layout(
        paper_bgcolor="#232a3b",
        plot_bgcolor="#232a3b",
        font={"color": "#e6e9f0"},
        xaxis={"title": "Day", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f"},
        yaxis={"title": "pH", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f", "range": [ylo, yhi]},
        legend={"orientation": "h", "yanchor": "top", "y": -0.25, "xanchor": "center", "x": 0.5},
        margin=dict(l=60, r=20, t=30, b=80),
    )

    # Viscosity traces
    visc_alias = ["viscosity", "viscosity cps", "visc", "cps", "viscosity (cps)"]
    visc_traces = extract_numeric_series(df_filt, visc_alias)

    visc_band_lower = None
    visc_band_upper = None
    visc_target = None
    visc_spec_text = ""
    visc_warn_text = ""

    if sel_formulas:
        chassis_list = [chassis_of(f) for f in sel_formulas]
        if len(set(chassis_list)) == 1:
            ch = chassis_list[0]
            spec2 = get_spec_for_formula(ch, "visc")
            if spec2:
                visc_band_lower = spec2.get("lower", None)
                visc_band_upper = spec2.get("upper", None)
                visc_target = spec2.get("target", None)
                if np.isfinite(visc_target):
                    visc_spec_text = f"target: {visc_target} cps (range: {visc_band_lower}–{visc_band_upper})"
                else:
                    visc_spec_text = f"range: {visc_band_lower}–{visc_band_upper}"

    all_visc_vals = []
    for df_line in visc_traces.values():
        all_visc_vals += df_line["VAL_NUM"].tolist()
    if any_out_of_range(all_visc_vals, visc_band_lower, visc_band_upper):
        visc_warn_text = "⚠ Failures"

    visc_fig = go.Figure()
    visc_fig.update_layout(shapes=build_band_shapes(visc_band_lower, visc_band_upper))
    for legend, series in visc_traces.items():
        visc_fig.add_trace(go.Scatter(
            x=series["DAY"], y=series["VAL_NUM"],
            mode="lines+markers",
            name=legend,
        ))
    vylo, vyhi = compute_y_range(list(visc_traces.values()), visc_band_lower, visc_band_upper)
    visc_fig.update_layout(
        paper_bgcolor="#232a3b",
        plot_bgcolor="#232a3b",
        font={"color": "#e6e9f0"},
        xaxis={"title": "Day", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f"},
        yaxis={"title": "Viscosity (cps)", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f",
               "range": [vylo, vyhi]},
        legend={"orientation": "h", "yanchor": "top", "y": -0.25, "xanchor": "center", "x": 0.5},
        margin=dict(l=60, r=20, t=30, b=80),
    )

    # Odor traces
    odor_aliases = ["odor grade", "odour grade", "odor-grade", "odour-grade", "odor score", "odour score"]
    odor_traces = extract_numeric_series(df_filt, odor_aliases)

    odor_warn = ""
    all_odor_vals = []
    for df_line in odor_traces.values():
        all_odor_vals += df_line["VAL_NUM"].tolist()
    if any([v < 3 for v in all_odor_vals if np.isfinite(v)]):
        odor_warn = "⚠ Failures"

    odor_fig = go.Figure()
    for legend, series in odor_traces.items():
        odor_fig.add_trace(go.Scatter(
            x=series["DAY"], y=series["VAL_NUM"],
            mode="lines+markers",
            name=legend,
        ))
    oylo, oyhi = compute_y_range(list(odor_traces.values()), None, None)
    odor_fig.update_layout(
        paper_bgcolor="#232a3b",
        plot_bgcolor="#232a3b",
        font={"color": "#e6e9f0"},
        xaxis={"title": "Day", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f"},
        yaxis={"title": "Odor Grade", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f",
               "range": [oylo, oyhi]},
        legend={"orientation": "h", "yanchor": "top", "y": -0.25, "xanchor": "center", "x": 0.5},
        margin=dict(l=60, r=20, t=30, b=80),
    )

    # Comments (Odor / Appearance)
    odor_comments_txt = summarize_comments(df_filt, ["odor", "odour"])
    appear_comments_txt = summarize_comments(df_filt, ["appearance"])

    sel_txt = f"Selected {len(sel_formulas)}" if sel_formulas else ""

    return (
        ph_fig,
        visc_fig,
        odor_fig,
        ph_spec_text,
        ph_warn_text,
        visc_spec_text,
        visc_warn_text,
        odor_warn,
        fail_style,
        failure_list_html,
        odor_comments_txt,
        appear_comments_txt,
        sel_txt,
    )


###############################################################################
# 6. Quick stats display bar
###############################################################################

from dash import no_update  # noqa: F401


@app.callback(
    Output("quick-stats-bar", "children"),
    Input("store-raw", "data"),
    Input("dd-formulas", "value"),
    Input("cond-checklist", "value"),
    Input("pack-checklist", "value"),
)
def quick_stats(raw_data, sel_formulas, sel_conditions, sel_packs):
    sel_formulas = sel_formulas or []
    sel_conditions = sel_conditions or []
    sel_packs = sel_packs or []

    chips = []
    chips.append(html.Div(
        f"Formulas {len(sel_formulas)}",
        style={"border": "1px solid #343c4f", "borderRadius": "999px", "padding": "4px 8px",
               "fontSize": "12px", "backgroundColor": "#232a3b"},
    ))
    chips.append(html.Div(
        f"Cond {len(sel_conditions)}",
        style={"border": "1px solid #343c4f", "borderRadius": "999px", "padding": "4px 8px",
               "fontSize": "12px", "backgroundColor": "#232a3b"},
    ))
    chips.append(html.Div(
        f"Pack {len(sel_packs)}",
        style={"border": "1px solid #343c4f", "borderRadius": "999px", "padding": "4px 8px",
               "fontSize": "12px", "backgroundColor": "#232a3b"},
    ))

    if raw_data:
        df = pd.DataFrame(raw_data)
        chips.append(html.Div(
            f"Rows {len(df)}",
            style={"border": "1px solid #343c4f", "borderRadius": "999px", "padding": "4px 8px",
                   "fontSize": "12px", "backgroundColor": "#232a3b"},
        ))

    return chips


###############################################################################
# 7. Toggle Explore / Regression / LOO tab panel visibility
###############################################################################

@app.callback(
    Output("panel-explore", "style"),
    Output("panel-reg", "style"),
    Output("panel-loo", "style"),
    Output("reg-y", "options"),
    Input("main-tabs", "value"),
)
def toggle_panels(active_tab):
    # Y dropdown options (for Regression)
    reg_y_opts = [
        {"label": "pH", "value": "pH"},
        {"label": "Viscosity", "value": "Viscosity"},
    ]

    if active_tab == "tab-explore":
        return {"display": "block"}, {"display": "none"}, {"display": "none"}, reg_y_opts
    elif active_tab == "tab-reg":
        return {"display": "none"}, {"display": "block"}, {"display": "none"}, reg_y_opts
    elif active_tab == "tab-similarity":
        return {"display": "none"}, {"display": "none"}, {"display": "block"}, reg_y_opts

    # fallback
    return {"display": "none"}, {"display": "none"}, {"display": "none"}, reg_y_opts


# --- Orphaned original block (commented out to avoid syntax errors, kept for parity) ---
# # Default styles
# style_explore = {"display": "block"}
# style_reg = {"display": "none"}
# # ✅ Always fixed Y options
# y_opts = [
#     {"label": "pH", "value": "pH"},
#     {"label": "Viscosity", "value": "Viscosity"},
# ]
# # ✅ Always fixed X options (if you still use them)
# x_opts = [
#     {"label": "Day", "value": "__DAY__"},
# ]
# # Panel visibility toggle
# if tabval == "tab-reg":
#     style_explore = {"display": "none"}
#     style_reg = {"display": "block"}
# return style_explore, style_reg, y_opts


###############################################################################
# 8. LOO ANOVA callback
###############################################################################

@app.callback(
    Output("loo-results", "children"),
    Input("btn-run-loo", "n_clicks"),
    State("store-raw", "data"),
    State("dd-formulas-loo", "value"),
    State("search-loo", "value"),
    prevent_initial_call=True,
)
def run_loo_anova(n, raw_data, selected_formulas, search_term):
    import pandas as pd
    from scipy import stats
    import numpy as np

    if not raw_data:
        return html.Div("No data uploaded.", style={"color": "orange"})

    df = pd.DataFrame(raw_data)
    df.columns = [c.lower().replace("&", "and").strip() for c in df.columns]

    formula_col = next((c for c in df.columns if "formula" in c), None)
    attr_col = next((c for c in df.columns if "attribute" in c), None)
    value_col = next((c for c in df.columns if "value" in c), None)

    if not all([formula_col, attr_col, value_col]):
        return html.Div("Required columns missing.", style={"color": "red"})

    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])

    if search_term:
        df = df[df[attr_col].str.contains(search_term, case=False, na=False)]

    if selected_formulas:
        df = df[df[formula_col].isin(selected_formulas)]

    panels = []
    for attr, g in df.groupby(attr_col):
        formulas = g[formula_col].unique()
        groups = [g[g[formula_col] == f][value_col].dropna().values for f in formulas]
        if len(groups) < 2:
            continue

        fstat, pval = stats.f_oneway(*groups)
        qval = min(pval * len(groups), 1.0)
        flag = "Significant" if qval < 0.05 else "OK"

        table = pd.DataFrame(
            [[attr, len(groups), fstat, pval, qval, flag]],
            columns=["Attribute", "N_Formulas", "F_stat", "p_value", "q_value", "Flag"],
        )

        panels.append(
            html.Div(
                [
                    html.H5(f"{attr}", style={"color": "#7ea4ff"}),
                    dash.dash_table.DataTable(
                        data=table.round(4).to_dict("records"),
                        columns=[{"name": c, "id": c} for c in table.columns],
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#232a3b",
                            "color": "#e6e9f0",
                            "fontWeight": "600",
                        },
                        style_cell={
                            "backgroundColor": "#1f2430",
                            "color": "#e6e9f0",
                            "fontSize": "12px",
                            "padding": "6px",
                        },
                    ),
                ],
                style={"marginBottom": "24px"},
            )
        )

    return panels if panels else html.Div("No ANOVA results available.", style={"color": "orange"})


###############################################################################
# 9. Regression callback (simple Y vs Day)
###############################################################################

@app.callback(
    Output("reg-plot", "figure"),
    Output("reg-stats", "children"),
    Input("btn-run-reg", "n_clicks"),
    State("store-raw", "data"),
    State("dd-formulas", "value"),
    State("cond-checklist", "value"),
    State("pack-checklist", "value"),
    State("reg-y", "value"),
    prevent_initial_call=True,
)
def run_regression(n_clicks, raw_data, sel_formulas, sel_conditions, sel_packs, y_attr):
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    if not raw_data:
        raise dash.exceptions.PreventUpdate
    if not y_attr:
        raise dash.exceptions.PreventUpdate

    x_sel = "Day"

    df = filter_rows(raw_data, sel_formulas or [], sel_conditions or [], sel_packs or [])

    # Focus rows with ATTRIBUTE == y_attr
    dY = df[df["ATTRIBUTE"] == y_attr].copy()
    if dY.empty:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="#232a3b",
            plot_bgcolor="#232a3b",
            font={"color": "#eef0e6"},
            xaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            yaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
        )
        return fig, "Not enough data."

    dY["DAY"] = dY["TIME"].apply(parse_day)
    dY["VAL_NUM"] = pd.to_numeric(dY["VALUE"].astype(str).str.replace(",", ""), errors="coerce")
    dY = dY.dropna(subset=["DAY", "VAL_NUM"])

    if len(dY) < 2:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="#232a3b",
            plot_bgcolor="#232a3b",
            font={"color": "#e6e9f0"},
            xaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
            yaxis={"gridcolor": "#343c4f", "linecolor": "#343c4f"},
        )
        return fig, "Not enough numeric points to regress."

    X = dY[["DAY"]].values.reshape(-1, 1)
    Y = dY["VAL_NUM"].values.reshape(-1, 1)

    lr = LinearRegression()
    lr.fit(X, Y)
    Y_pred = lr.predict(X)

    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])

    ss_res = np.sum((Y - Y_pred) ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dY["DAY"], y=dY["VAL_NUM"],
        mode="markers", name="Data",
    ))

    order = np.argsort(dY["DAY"].values)
    x_line = dY["DAY"].values[order]
    y_line = Y_pred.flatten()[order]
    fig.add_trace(go.Scatter(
        x=x_line, y=y_line,
        mode="lines", name="Fit",
    ))

    fig.update_layout(
        paper_bgcolor="#232a3b",
        plot_bgcolor="#232a3b",
        font={"color": "#e6e9f0"},
        xaxis={"title": "Day", "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f"},
        yaxis={"title": y_attr, "gridcolor": "#343c4f", "linecolor": "#343c4f", "zerolinecolor": "#343c4f"},
        margin=dict(l=60, r=20, t=30, b=80),
    )

    stats_text = dedent(f"""
    Y = {y_attr}
    X = {x_sel if x_sel != "__DAY__" else "Day"}
    Linear model: Y ≈ {intercept:.4g} + {slope:.4g}·X
    R² = {r2:.4f}
    Points used = {len(dY)}
    """).strip()

    return fig, stats_text


###############################################################################
# 10. Run the app
###############################################################################

if __name__ == "__main__":
    import importlib.util
    import subprocess
    import sys
    import webbrowser

    def install_if_missing(package):
        if importlib.util.find_spec(package) is None:
            print(f"📦 Installing {package} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

    for pkg in ["dash", "pandas", "plotly", "numpy", "openpyxl", "scikit-learn"]:
        install_if_missing(pkg)

    print("🚀 Launching dashboard at: http://127.0.0.1:8050")
    webbrowser.open("http://127.0.0.1:8050")

    app.run(debug=True)
