"""
Interactive Streamlit Dashboard for JIE42903 Evolutionary Computing Group Project:
"Multi-Objective Swarm Intelligence Feature Selection for Lightweight Phishing Website Detection."

Full 4-algorithm group architecture:
  - ABC (`abc.py`) — Completed individual module (Binary Artificial Bee Colony)
  - PSO (`pso.py`) — Teammate plug-in slot (Particle Swarm Optimization)
  - ACO (`aco.py`) — Teammate plug-in slot (Ant Colony Optimization)
  - FA  (`fa.py`)  — Teammate plug-in slot (Firefly Algorithm)

Teammates simply implement their function in `pso.py` / `aco.py` / `fa.py`, set
`IS_IMPLEMENTED = True`, and refresh Streamlit — no edits to `app.py` required.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure sibling modules (`core.py`, `abc.py`, `pso.py`, `aco.py`, `fa.py`) resolve anywhere.
_PROJECT_DIR = Path(__file__).resolve().parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from core import (
    DEFAULT_ALPHAS,
    DEFAULT_DATASET_PATH,
    DOWNLOAD_INSTRUCTIONS,
    SUPPORTED_CLASSIFIERS,
    AlgorithmPlugin,
    DatasetSplit,
    FeatureSelectionEvaluator,
    build_teammate_schema_example,
    discover_algorithm_plugins,
    extract_pareto_front,
    load_algorithm_summaries,
    load_json,
    load_phishing_dataset,
    validate_algorithm_result,
)

# Semantic Design Tokens
PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1E40AF",
    "teal": "#0D9488",
    "emerald": "#059669",
    "crimson": "#E11D48",
    "amber": "#D97706",
    "violet": "#7C3AED",
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_300": "#CBD5E1",
    "slate_200": "#E2E8F0",
    "slate_100": "#F1F5F9",
    "bg": "#F8FAFC",
}

ALGO_COLORS: Dict[str, str] = {
    "ABC": PALETTE["primary"],
    "PSO": PALETTE["teal"],
    "ACO": PALETTE["violet"],
    "FA": PALETTE["amber"],
}

PLOTLY_CONFIG: Dict[str, Any] = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

# ---------------------------------------------------------------------------
# Page Setup & Custom Design System CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SwarmFS Studio — Phishing Feature Selection",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F172A;
        }

        header[data-testid="stHeader"] {
            height: 2.85rem !important;
            background: rgba(248, 250, 252, 0.90) !important;
            backdrop-filter: blur(6px);
        }

        .block-container {
            padding-top: 3.15rem !important;
            padding-bottom: 3rem !important;
            max-width: 1380px !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #F1F5F9;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
            gap: 0.7rem !important;
        }

        /* Docked permanent sidebar on desktop (>= 769px); keeps mobile collapse intact */
        @media (min-width: 769px) {
            header[data-testid="stHeader"] {
                display: none !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"],
            div[data-testid="stSidebarCollapseButton"],
            button[data-testid="stSidebarCollapseButton"],
            div[data-testid="collapsedControl"] {
                display: none !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
                padding-top: 1.2rem !important;
                padding-bottom: 1.2rem !important;
            }
            .block-container {
                padding-top: 1.2rem !important;
            }
        }
        .sidebar-section {
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #0F172A;
            border-top: 1px solid #E2E8F0;
            padding: 0.85rem 0 0.45rem 0;
            margin: 0.4rem 0 0.2rem 0;
        }
        .sidebar-section-first {
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #0F172A;
            padding: 0.2rem 0 0.45rem 0;
            margin: 0.15rem 0 0.2rem 0;
        }

        /* Slim Single-Line Top Bar */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.65rem;
            padding: 0.25rem 0 0.85rem 0;
            margin-bottom: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .topbar-left {
            display: flex;
            align-items: baseline;
            gap: 0.55rem;
            flex-wrap: wrap;
        }
        .topbar-title {
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0;
        }
        .topbar-course {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #2563EB;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.14rem 0.48rem;
        }
        .topbar-pills {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.42rem;
        }
        .topbar-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #334155;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            font-variant-numeric: tabular-nums;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Polished Segmented Tabs */
        div[data-baseweb="tab-list"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.3rem;
            gap: 0.3rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 1.15rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.52rem 1.05rem !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: #475569 !important;
            border: none !important;
            transition: all 0.16s ease;
        }
        button[data-baseweb="tab"]:hover {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28);
        }
        div[data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Bordered Streamlit containers styled as crisp cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02);
        }

        /* Custom KPI Card */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.15rem 0.95rem 1.15rem;
            position: relative;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-accent {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.62rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #0F172A;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }
        .kpi-footer {
            margin-top: 0.45rem;
            display: flex;
            align-items: center;
            gap: 0.4rem;
            flex-wrap: wrap;
        }
        .kpi-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }
        .badge-good  { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .badge-bad   { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
        .badge-info  { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
        .badge-teal  { background: #F0FDFA; color: #0F766E; border: 1px solid #99F6E4; }
        .badge-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
        .badge-muted { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }

        /* Section headers */
        .section-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.015em;
            margin: 0.1rem 0 0.15rem 0;
        }
        .section-sub {
            font-size: 0.84rem;
            color: #64748B;
            margin: 0 0 0.85rem 0;
        }

        /* ABC Phase Cards */
        .phase-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .phase-num {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.18rem 0.52rem;
            border-radius: 6px;
            margin-bottom: 0.55rem;
        }
        .phase-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .phase-body {
            font-size: 0.83rem;
            color: #475569;
            line-height: 1.55;
            margin: 0;
        }
        .mono-chip {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.24rem 0.5rem;
            color: #1E293B;
            display: inline-block;
            margin-top: 0.55rem;
        }

        /* Feature chips */
        .chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-top: 0.35rem;
        }
        .feat-chip-on {
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 500;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            border-radius: 7px;
            padding: 0.24rem 0.58rem;
        }
        .feat-chip-off {
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #94A3B8;
            background: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 7px;
            padding: 0.22rem 0.54rem;
        }

        /* Sidebar brand & balance meter */
        .sidebar-brand {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand-title {
            font-size: 0.92rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #64748B;
            margin: 0.15rem 0 0 0;
        }
        .alpha-meter-track {
            width: 100%;
            height: 7px;
            background: #CCFBF1;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.35rem 0 0.25rem 0;
        }
        .alpha-meter-fill {
            height: 100%;
            background: linear-gradient(90deg, #2563EB, #3B82F6);
            border-radius: 999px;
        }
        .alpha-meter-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.71rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.55rem;
        }

        /* Algorithm cards & Teammate Placeholder card */
        .algo-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.05rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }
        .algo-card-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.42rem;
        }
        .algo-code {
            font-size: 1rem;
            font-weight: 800;
            color: #0F172A;
        }
        .algo-name {
            font-size: 0.82rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.35rem;
        }
        .algo-desc {
            font-size: 0.78rem;
            color: #64748B;
            line-height: 1.48;
            margin-bottom: 0.55rem;
        }
        .algo-meta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #475569;
        }
        .slot-banner {
            background: #F8FAFC;
            border: 1.5px dashed #CBD5E1;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
        }
        .slot-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.35rem 0 0.3rem 0;
        }
        .slot-desc {
            font-size: 0.86rem;
            color: #475569;
            margin: 0 0 0.85rem 0;
            line-height: 1.55;
        }

        button[kind="primary"] {
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.15rem !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.24) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Reusable UI Component Renderers
# ---------------------------------------------------------------------------


def _render_kpi_card(
    label: str,
    value: str,
    badge_text: str = "",
    badge_kind: str = "info",
    accent_color: str = PALETTE["primary"],
    subtext: str = "",
) -> None:
    badge_html = (
        f'<span class="kpi-badge badge-{badge_kind}">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    sub_html = (
        f'<span style="font-size:0.74rem;color:#64748B;">{html.escape(subtext)}</span>'
        if subtext
        else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background:{accent_color};"></div>
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-footer">{badge_html}{sub_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="section-heading">{html.escape(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def _render_feature_chips(
    selected_features: Sequence[str],
    all_features: Optional[Sequence[str]] = None,
    show_excluded: bool = True,
) -> None:
    selected_set = set(selected_features)
    chips_on = "".join(
        f'<span class="feat-chip-on"><span style="color:#0D9488;">●</span> {html.escape(f)}</span>'
        for f in selected_features
    )
    st.markdown(f'<div class="chip-wrap">{chips_on}</div>', unsafe_allow_html=True)

    if show_excluded and all_features is not None:
        excluded = [f for f in all_features if f not in selected_set]
        if excluded:
            st.markdown(
                f'<div style="font-size:0.74rem;font-weight:700;color:#64748B;text-transform:uppercase;'
                f'letter-spacing:0.05em;margin-top:0.85rem;">Pruned Features ({len(excluded)})</div>',
                unsafe_allow_html=True,
            )
            chips_off = "".join(
                f'<span class="feat-chip-off">○ {html.escape(f)}</span>'
                for f in excluded
            )
            st.markdown(f'<div class="chip-wrap">{chips_off}</div>', unsafe_allow_html=True)


def _render_teammate_placeholder(
    plugin: AlgorithmPlugin,
    wired_params: Dict[str, Any],
) -> None:
    """Render a clean integration card whenever a teammate module is not implemented yet."""
    st.markdown(
        f"""
        <div class="slot-banner">
            <span class="kpi-badge badge-amber">TEAMMATE MODULE SLOT · READY FOR CODE</span>
            <div class="slot-title">{html.escape(plugin.code)} — {html.escape(plugin.full_name)}</div>
            <p class="slot-desc">
                This slot is pre-wired to <code>{html.escape(plugin.filename)}</code>.
                Your teammate does <strong>not</strong> need to edit <code>app.py</code> — as soon as they
                implement <code>{html.escape(plugin.function_name)}(...)</code> and set
                <code>IS_IMPLEMENTED = True</code>, live execution, convergence plots, feature chips,
                and Pareto sweeps will unlock automatically.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if plugin.load_error:
        st.error(plugin.load_error)

    c1, c2 = st.columns([1.15, 1.0], gap="medium")
    with c1:
        with st.container(border=True):
            _render_section_header(
                f"3-Step Plug-In Checklist for {plugin.code}",
                f"Target file: {plugin.filename}",
            )
            st.markdown(
                f"""
                1. Open **`{plugin.filename}`** in the project folder and implement **`{plugin.function_name}(evaluator, ...)`**.
                2. Evaluate candidate 30-bit masks via `evaluator.evaluate(mask, alpha=eff_alpha, rng=rng)` and return the standardized dictionary (validated by `core.validate_algorithm_result`).
                3. Change **`IS_IMPLEMENTED = True`** at the top of `{plugin.filename}` and press **`R`** in Streamlit.
                """
            )
    with c2:
        with st.container(border=True):
            _render_section_header(
                "Sidebar Parameters Pre-Wired to This Slot",
                f"Passed automatically into `{plugin.function_name}(...)` once active.",
            )
            st.json(wired_params)


# ---------------------------------------------------------------------------
# Caching Helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _cached_load_local_dataset(
    filepath: str,
    sample_size: Optional[int],
) -> DatasetSplit:
    return load_phishing_dataset(filepath=filepath, sample_size=sample_size)


@st.cache_data(show_spinner=False)
def _cached_load_preview_df(filepath: str) -> pd.DataFrame:
    return pd.read_csv(filepath, nrows=12)


@st.cache_data(show_spinner=False)
def _cached_all_features_baseline(
    filepath: str,
    sample_size: Optional[int],
    classifier_name: str,
    alpha: float,
) -> Dict[str, Any]:
    data = load_phishing_dataset(filepath=filepath, sample_size=sample_size)
    ev = FeatureSelectionEvaluator(data=data, classifier_name=classifier_name, alpha=alpha)
    return ev.evaluate_all_features(alpha=alpha)


# ---------------------------------------------------------------------------
# Interactive Plotly Chart Builders
# ---------------------------------------------------------------------------


def _apply_plotly_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 430,
    show_legend: bool = True,
    bottom_margin: Optional[int] = None,
    legend_y: float = -0.22,
) -> go.Figure:
    eff_bottom = bottom_margin if bottom_margin is not None else (96 if show_legend else 54)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=14.5, color=PALETTE["slate_900"]),
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
        )
        if title
        else None,
        font=dict(family="Inter, sans-serif", size=12, color=PALETTE["slate_700"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=72, r=24, t=52 if title else 24, b=eff_bottom),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=11.5, color=PALETTE["slate_700"]),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(family="Inter, sans-serif", size=12, color="#F8FAFC"),
        ),
        xaxis=dict(
            title=dict(
                text=xaxis_title,
                standoff=12,
                font=dict(size=12, color=PALETTE["slate_700"]),
            ),
            automargin=True,
            showgrid=True,
            gridcolor="#E2E8F0",
            gridwidth=1,
            zeroline=False,
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color=PALETTE["slate_500"]),
        ),
        yaxis=dict(
            title=dict(
                text=yaxis_title,
                standoff=14,
                font=dict(size=12, color=PALETTE["slate_700"]),
            ),
            automargin=True,
            showgrid=True,
            gridcolor="#E2E8F0",
            gridwidth=1,
            zeroline=False,
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color=PALETTE["slate_500"]),
        ),
    )
    return fig


def make_class_donut_plotly(class_dist: Dict[int, int]) -> go.Figure:
    c0 = class_dist.get(0, 0)
    c1 = class_dist.get(1, 0)
    total = c0 + c1
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Class 0 (Original -1)", "Class 1 (Original +1)"],
                values=[c0, c1],
                hole=0.64,
                marker=dict(
                    colors=["#F43F5E", "#0D9488"],
                    line=dict(color="#FFFFFF", width=3),
                ),
                textinfo="percent",
                textfont=dict(size=12.5, color="#FFFFFF", family="Inter, sans-serif"),
                hovertemplate="<b>%{label}</b><br>Rows: %{value:,}<br>Share: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#64748B'>Active Rows</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=17, color=PALETTE["slate_900"], family="Inter, sans-serif"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=295,
        margin=dict(l=12, r=12, t=18, b=16),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color=PALETTE["slate_700"]),
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#F8FAFC"),
    )
    return fig


def make_live_convergence_plotly(
    convergence_curve: Sequence[float],
    baseline_fitness: float,
    alpha: float,
    algo_code: str = "ABC",
) -> go.Figure:
    iters = list(range(1, len(convergence_curve) + 1))
    accent = ALGO_COLORS.get(algo_code, PALETTE["primary"])
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=iters,
            y=list(convergence_curve),
            mode="lines+markers",
            name=f"{algo_code} Best Fitness",
            line=dict(color=accent, width=2.8),
            marker=dict(size=5, color="#FFFFFF", line=dict(color=accent, width=1.8)),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate=f"<b>{algo_code} · Iteration %{{x}}</b><br>Best Fitness: %{{y:.5f}}<extra></extra>",
        )
    )
    fig.add_hline(
        y=baseline_fitness,
        line_dash="dash",
        line_color=PALETTE["crimson"],
        line_width=1.8,
        annotation_text=f"All 30 Features ({baseline_fitness:.4f})",
        annotation_position="top right",
        annotation_font=dict(size=11, color=PALETTE["crimson"]),
    )

    _apply_plotly_theme(
        fig,
        title=f"{algo_code} Convergence Trajectory (α = {alpha:.2f})",
        xaxis_title="Iteration",
        yaxis_title="Objective Cost f(x)  ↓ Lower is Better",
        height=430,
    )
    fig.update_layout(hovermode="x unified")
    return fig


def make_pareto_plotly(
    evaluated_solutions: Sequence[Dict[str, Any]],
    pareto_front: Sequence[Dict[str, Any]],
    all_features_acc: float,
    total_features: int,
    alpha_points: Optional[Sequence[Dict[str, Any]]] = None,
    title: str = "Accuracy vs. Selected Features — Pareto Frontier",
) -> go.Figure:
    fig = go.Figure()

    if evaluated_solutions:
        ex = [int(s["num_features"]) for s in evaluated_solutions]
        ey = [float(s["accuracy"]) * 100.0 for s in evaluated_solutions]
        ef1 = [float(s.get("f1_score", 0.0)) * 100.0 for s in evaluated_solutions]
        fig.add_trace(
            go.Scatter(
                x=ex,
                y=ey,
                mode="markers",
                name=f"Explored ({len(evaluated_solutions):,})",
                marker=dict(color="rgba(148, 163, 184, 0.38)", size=6),
                customdata=ef1,
                hovertemplate=(
                    "<b>Explored Subset</b><br>Features: %{x}/"
                    f"{total_features}<br>Accuracy: %{{y:.2f}}%<br>F1-Score: %{{customdata:.2f}}%<extra></extra>"
                ),
            )
        )

    if alpha_points:
        alpha_colors = ["#0EA5E9", "#10B981", "#F59E0B", "#7C3AED", "#EC4899"]
        for i, pt in enumerate(alpha_points):
            mx = float(pt.get("num_features_mean", pt.get("num_features", 0)))
            my = float(pt.get("accuracy_mean", pt.get("accuracy", 0))) * 100.0
            a_val = float(pt["alpha"])
            fig.add_trace(
                go.Scatter(
                    x=[mx],
                    y=[my],
                    mode="markers",
                    name=f"α={a_val:.2f}",
                    marker=dict(
                        symbol="diamond",
                        size=11,
                        color=alpha_colors[i % len(alpha_colors)],
                        line=dict(color="#0F172A", width=1.2),
                    ),
                    hovertemplate=(
                        f"<b>α = {a_val:.2f}</b><br>"
                        f"Features: {mx:.1f}/{total_features}<br>"
                        f"Accuracy: {my:.2f}%<extra></extra>"
                    ),
                )
            )

    if pareto_front:
        px = [int(s["num_features"]) for s in pareto_front]
        py = [float(s["accuracy"]) * 100.0 for s in pareto_front]
        pf_custom = [
            [
                float(s.get("f1_score", 0.0)) * 100.0,
                (1.0 - int(s["num_features"]) / total_features) * 100.0,
            ]
            for s in pareto_front
        ]
        fig.add_trace(
            go.Scatter(
                x=px,
                y=py,
                mode="lines+markers",
                name=f"Pareto Front ({len(pareto_front)} pts)",
                line=dict(color=PALETTE["crimson"], width=2.8),
                marker=dict(size=9.5, color=PALETTE["crimson"], line=dict(color="#FFFFFF", width=2)),
                customdata=pf_custom,
                hovertemplate=(
                    "<b>Pareto-Optimal Solution</b><br>"
                    f"Features: %{{x}}/{total_features} (-%{{customdata[1]:.1f}}%)<br>"
                    "Accuracy: %{y:.2f}%<br>"
                    "F1-Score: %{customdata[0]:.2f}%<extra></extra>"
                ),
            )
        )

    base_pct = all_features_acc * 100.0
    fig.add_hline(
        y=base_pct,
        line_dash="dot",
        line_color=PALETTE["slate_700"],
        line_width=1.6,
        annotation_text=f"All {total_features} Features ({base_pct:.2f}%)",
        annotation_position="top left",
        annotation_yshift=4,
        annotation_font=dict(size=11, color=PALETTE["slate_700"]),
    )
    fig.add_trace(
        go.Scatter(
            x=[total_features],
            y=[base_pct],
            mode="markers",
            name="All 30 Baseline",
            marker=dict(symbol="star", size=14, color=PALETTE["slate_900"]),
            hovertemplate=f"<b>All {total_features} Features</b><br>Accuracy: {base_pct:.2f}%<extra></extra>",
        )
    )

    _apply_plotly_theme(
        fig,
        title=title,
        xaxis_title=f"Selected Features (out of {total_features})  ← More Lightweight",
        yaxis_title="Classification Accuracy (%)",
        height=500,
        bottom_margin=118,
        legend_y=-0.20,
    )
    all_y_vals = [base_pct]
    if evaluated_solutions:
        all_y_vals.extend(float(s["accuracy"]) * 100.0 for s in evaluated_solutions)
    if pareto_front:
        all_y_vals.extend(float(s["accuracy"]) * 100.0 for s in pareto_front)
    y_min = max(0.0, min(all_y_vals) - 2.0)
    y_max = min(101.5, max(all_y_vals) + 2.8)
    fig.update_xaxes(range=[0, total_features + 1.8], dtick=5)
    fig.update_yaxes(range=[y_min, y_max])
    return fig


def make_feature_frequency_plotly(feature_freq_records: Sequence[Dict[str, Any]]) -> go.Figure:
    ordered = sorted(feature_freq_records, key=lambda r: (r["frequency"], r["feature"]))
    names = [r["feature"] for r in ordered]
    pcts = [float(r["frequency"]) * 100.0 for r in ordered]
    colors = [
        PALETTE["teal"] if p >= 75.0 else PALETTE["amber"] if p >= 40.0 else "#94A3B8"
        for p in pcts
    ]
    custom = [
        [
            int(r.get("count", 0)),
            int(r.get("total_runs", 0)),
            float(r.get("baseline_frequency", 0.0)) * 100.0,
            float(r.get("multiobjective_frequency", 0.0)) * 100.0,
        ]
        for r in ordered
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                y=names,
                x=pcts,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{p:.0f}%" for p in pcts],
                textposition="outside",
                textfont=dict(size=10.5, color=PALETTE["slate_700"]),
                customdata=custom,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Overall: %{x:.1f}% (%{customdata[0]}/%{customdata[1]} runs)<br>"
                    "Baseline (α=1.0): %{customdata[2]:.1f}%<br>"
                    "Multi-Objective: %{customdata[3]:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.add_vline(x=50, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig.add_vline(x=75, line_dash="dash", line_color=PALETTE["teal"], line_width=1)

    _apply_plotly_theme(
        fig,
        title="Phishing Feature Selection Consistency Across Runs",
        xaxis_title="Selection Frequency (%)",
        yaxis_title="",
        height=max(460, len(names) * 23),
        show_legend=False,
    )
    fig.update_xaxes(range=[0, 112])
    fig.update_yaxes(showgrid=False, tickfont=dict(family="JetBrains Mono, monospace", size=11))
    return fig


def make_comparison_convergence_plotly(summaries: Sequence[Dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    fill_map = {
        "ABC": "rgba(37, 99, 235, 0.14)",
        "PSO": "rgba(13, 148, 136, 0.14)",
        "ACO": "rgba(124, 58, 237, 0.14)",
        "FA": "rgba(217, 119, 6, 0.14)",
    }

    all_feat_err: Optional[float] = None
    for idx, summary in enumerate(summaries):
        algo = str(summary.get("algorithm", f"Algo {idx + 1}")).upper()
        base = summary.get("baseline_summary", {})
        mean_curve = base.get("mean_convergence_curve")
        std_curve = base.get("std_convergence_curve")
        if not mean_curve:
            continue

        line_col = ALGO_COLORS.get(algo, PALETTE["primary"])
        fill_col = fill_map.get(algo, "rgba(37, 99, 235, 0.14)")
        mean_arr = np.asarray(mean_curve, dtype=float)
        iters = list(range(1, len(mean_arr) + 1))

        if std_curve and len(std_curve) == len(mean_curve):
            std_arr = np.asarray(std_curve, dtype=float)
            upper = np.clip(mean_arr + std_arr, 0.0, 1.0).tolist()
            lower = np.clip(mean_arr - std_arr, 0.0, 1.0).tolist()
            fig.add_trace(
                go.Scatter(
                    x=iters + iters[::-1],
                    y=upper + lower[::-1],
                    fill="toself",
                    fillcolor=fill_col,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=iters,
                y=mean_arr.tolist(),
                mode="lines",
                name=f"{algo} (Mean)",
                line=dict(color=line_col, width=2.6),
                hovertemplate=f"<b>{algo}</b> · Iter %{{x}}<br>Fitness: %{{y:.5f}}<extra></extra>",
            )
        )
        if all_feat_err is None and "all_features_baseline" in summary:
            all_feat_err = 1.0 - float(summary["all_features_baseline"]["accuracy"])

    if all_feat_err is not None:
        fig.add_hline(
            y=all_feat_err,
            line_dash="dash",
            line_color=PALETTE["slate_700"],
            line_width=1.5,
            annotation_text=f"All 30 Error ({all_feat_err:.4f})",
            annotation_position="top right",
            annotation_font=dict(size=11, color=PALETTE["slate_700"]),
        )

    _apply_plotly_theme(
        fig,
        title="Baseline Convergence Comparison (α = 1.0)",
        xaxis_title="Iteration",
        yaxis_title="Mean Best Fitness f(x)",
        height=435,
    )
    fig.update_layout(hovermode="x unified")
    return fig


def make_comparison_pareto_plotly(summaries: Sequence[Dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    symbols = {"ABC": "circle", "PSO": "square", "ACO": "triangle-up", "FA": "diamond"}

    total_features = 30
    all_feat_acc: Optional[float] = None
    for idx, summary in enumerate(summaries):
        algo = str(summary.get("algorithm", f"Algo {idx + 1}")).upper()
        pf = summary.get("pareto_front", [])
        if "config" in summary:
            total_features = int(summary["config"].get("total_features", total_features))
        if all_feat_acc is None and "all_features_baseline" in summary:
            all_feat_acc = float(summary["all_features_baseline"]["accuracy"])
        if not pf:
            continue
        fig.add_trace(
            go.Scatter(
                x=[int(p["num_features"]) for p in pf],
                y=[float(p["accuracy"]) * 100.0 for p in pf],
                mode="lines+markers",
                name=f"{algo} Pareto Front",
                line=dict(color=ALGO_COLORS.get(algo, PALETTE["primary"]), width=2.4),
                marker=dict(symbol=symbols.get(algo, "circle"), size=8.5, line=dict(color="#FFFFFF", width=1.4)),
                hovertemplate=f"<b>{algo}</b><br>Features: %{{x}}/{total_features}<br>Accuracy: %{{y:.2f}}%<extra></extra>",
            )
        )

    if all_feat_acc is not None:
        fig.add_hline(
            y=all_feat_acc * 100.0,
            line_dash="dot",
            line_color=PALETTE["slate_700"],
            line_width=1.5,
            annotation_text=f"All {total_features} ({all_feat_acc * 100.0:.2f}%)",
            annotation_position="bottom left",
            annotation_font=dict(size=11, color=PALETTE["slate_700"]),
        )

    _apply_plotly_theme(
        fig,
        title="Multi-Algorithm Pareto Frontier Comparison",
        xaxis_title=f"Selected Features (out of {total_features})",
        yaxis_title="Classification Accuracy (%)",
        height=435,
    )
    fig.update_xaxes(range=[0, total_features + 1.8], dtick=5)
    return fig


def make_live_h2h_convergence_plotly(
    live_results: Dict[str, Dict[str, Any]],
    baseline_fitness: float,
    alpha: float,
) -> go.Figure:
    fig = go.Figure()
    for code, res in live_results.items():
        curve = res["convergence_curve"]
        iters = list(range(1, len(curve) + 1))
        fig.add_trace(
            go.Scatter(
                x=iters,
                y=curve,
                mode="lines+markers",
                name=f"{code} ({res['accuracy']*100:.2f}%, {res['num_features']} feat)",
                line=dict(color=ALGO_COLORS.get(code, PALETTE["primary"]), width=2.5),
                marker=dict(size=4.5),
                hovertemplate=f"<b>{code}</b> · Iter %{{x}}<br>Fitness: %{{y:.5f}}<extra></extra>",
            )
        )
    fig.add_hline(
        y=baseline_fitness,
        line_dash="dash",
        line_color=PALETTE["slate_700"],
        line_width=1.5,
        annotation_text=f"All 30 ({baseline_fitness:.4f})",
        annotation_position="top right",
    )
    _apply_plotly_theme(
        fig,
        title=f"Live Head-to-Head Convergence (α = {alpha:.2f})",
        xaxis_title="Iteration",
        yaxis_title="Best Fitness f(x)",
        height=430,
    )
    fig.update_layout(hovermode="x unified")
    return fig


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------


def main() -> None:
    _inject_custom_css()

    # Auto-discover all 4 group modules: abc.py, pso.py, aco.py, fa.py
    plugins: Dict[str, AlgorithmPlugin] = discover_algorithm_plugins(_PROJECT_DIR)
    algo_codes = list(plugins.keys())
    ready_codes = [c for c, p in plugins.items() if p.is_implemented]

    # -----------------------------------------------------------------------
    # Sidebar Control Panel
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">SwarmFS Control Panel</div>
                <div class="sidebar-brand-sub">JIE42903 · {len(ready_codes)}/4 Swarm Modules Ready</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-first">1 · Swarm Algorithm</div>', unsafe_allow_html=True)
        selected_code = st.selectbox(
            "Select algorithm",
            options=algo_codes,
            format_func=lambda c: (
                f"{c} · {'Ready' if plugins[c].is_implemented else 'Teammate Slot'}"
            ),
            index=0,
            label_visibility="collapsed",
        )
        active_plugin = plugins[selected_code]
        st.caption(active_plugin.full_name)

        st.markdown('<div class="sidebar-section">2 · Shared Swarm Parameters</div>', unsafe_allow_html=True)
        population_size = st.slider(
            "Population / Swarm size",
            min_value=10,
            max_value=60,
            value=24,
            step=2,
            help="Fair per-iteration budget shared across ABC, PSO, ACO, and FA.",
        )
        if selected_code == "ABC":
            st.caption(f"Food sources: **{population_size // 2}** · ~{population_size} evals/iter")

        max_iter = st.slider(
            "Max iterations",
            min_value=10,
            max_value=120,
            value=30,
            step=5,
        )
        alpha = st.slider(
            "Multi-objective weight (α)",
            min_value=0.50,
            max_value=1.00,
            value=0.90,
            step=0.01,
            help="α = 1.0 optimizes accuracy only; smaller α rewards lighter feature subsets.",
        )
        acc_pct = int(round(alpha * 100))
        red_pct = 100 - acc_pct
        st.markdown(
            f"""
            <div class="alpha-meter-track">
                <div class="alpha-meter-fill" style="width:{acc_pct}%;"></div>
            </div>
            <div class="alpha-meter-labels">
                <span style="color:#1D4ED8;">Error {acc_pct}%</span>
                <span style="color:#0F766E;">Reduction {red_pct}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Dynamic algorithm-specific hyperparameters (pre-wired for all 4 algorithms)
        st.markdown(
            f'<div class="sidebar-section">3 · {html.escape(selected_code)}-Specific Parameters</div>',
            unsafe_allow_html=True,
        )
        algo_specific_kwargs: Dict[str, Any] = {}
        if selected_code == "ABC":
            abc_limit = st.slider(
                "Scout abandonment limit",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
                help="Abandon & reinitialize food sources after `limit` non-improving trials.",
            )
            algo_specific_kwargs["limit"] = abc_limit
        elif selected_code == "PSO":
            pso_w = st.slider("Inertia weight (w)", 0.20, 1.00, 0.72, 0.02)
            pso_c1 = st.slider("Cognitive weight (c1)", 0.50, 2.50, 1.49, 0.05)
            pso_c2 = st.slider("Social weight (c2)", 0.50, 2.50, 1.49, 0.05)
            algo_specific_kwargs.update({"w": pso_w, "c1": pso_c1, "c2": pso_c2})
        elif selected_code == "ACO":
            aco_rho = st.slider("Evaporation rate (ρ)", 0.05, 0.80, 0.20, 0.05)
            aco_tau0 = st.slider("Initial pheromone (τ₀)", 0.10, 5.00, 1.00, 0.10)
            aco_beta = st.slider("Heuristic weight (β)", 0.00, 3.00, 1.00, 0.10)
            algo_specific_kwargs.update({"rho": aco_rho, "tau0": aco_tau0, "beta": aco_beta})
        elif selected_code == "FA":
            fa_beta0 = st.slider("Base attractiveness (β₀)", 0.20, 2.00, 1.00, 0.10)
            fa_gamma = st.slider("Light absorption (γ)", 0.05, 3.00, 1.00, 0.05)
            fa_step = st.slider("Randomization step (α_step)", 0.05, 1.00, 0.25, 0.05)
            algo_specific_kwargs.update(
                {"beta0": fa_beta0, "gamma": fa_gamma, "step_alpha": fa_step}
            )

        with st.expander("Advanced Settings", expanded=False):
            if selected_code == "ABC":
                binarization = st.selectbox(
                    "Sigmoid binarization",
                    options=["stochastic", "threshold"],
                    index=0,
                )
                modification_rate = st.slider(
                    "Modification rate (MR)",
                    min_value=0.0,
                    max_value=0.50,
                    value=0.15,
                    step=0.05,
                )
                algo_specific_kwargs["binarization"] = binarization
                algo_specific_kwargs["modification_rate"] = modification_rate
            seed = int(
                st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)
            )

    # -----------------------------------------------------------------------
    # Load Fixed Shared Benchmark Dataset (phishing.csv, full 11,055 rows, Decision Tree)
    # -----------------------------------------------------------------------
    sample_size: Optional[int] = None
    classifier_name: str = "decision_tree"
    resolved_csv = Path(DEFAULT_DATASET_PATH)
    if not resolved_csv.is_file() and (_PROJECT_DIR / DEFAULT_DATASET_PATH).is_file():
        resolved_csv = _PROJECT_DIR / DEFAULT_DATASET_PATH
    dataset_path = str(resolved_csv)

    dataset: Optional[DatasetSplit] = None
    preview_df: Optional[pd.DataFrame] = None
    dataset_error: Optional[str] = None

    try:
        dataset = _cached_load_local_dataset(dataset_path, sample_size=sample_size)
        preview_df = _cached_load_preview_df(dataset_path)
    except Exception as exc:
        dataset_error = str(exc)

    baseline_metrics: Optional[Dict[str, Any]] = None
    if dataset is not None:
        baseline_metrics = _cached_all_features_baseline(
            filepath=dataset_path,
            sample_size=sample_size,
            classifier_name=classifier_name,
            alpha=alpha,
        )

    # -----------------------------------------------------------------------
    # Slim Single-Line Top Bar
    # -----------------------------------------------------------------------
    ds_pill_text = (
        f"{dataset.total_rows_original:,} rows · {dataset.n_features} features"
        if dataset is not None
        else "phishing.csv missing"
    )
    ds_dot_color = "#10B981" if dataset is not None else "#F43F5E"
    clf_short = "Decision Tree" if classifier_name == "decision_tree" else "KNN (k=5)"

    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-left">
                <span class="topbar-title">Phishing Feature Selection</span>
                <span class="topbar-course">JIE42903</span>
            </div>
            <div class="topbar-pills">
                <span class="topbar-pill"><span class="status-dot" style="background:{ds_dot_color};"></span>{html.escape(ds_pill_text)}</span>
                <span class="topbar-pill"><span class="status-dot" style="background:{ALGO_COLORS.get(selected_code, '#2563EB')};"></span>Active: {html.escape(selected_code)}</span>
                <span class="topbar-pill">α = {alpha:.2f}</span>
                <span class="topbar-pill"><span class="status-dot" style="background:#0D9488;"></span>{len(ready_codes)}/4 Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Structured 4-Tab Navigation
    # -----------------------------------------------------------------------
    tab_overview, tab_runner, tab_pareto, tab_compare = st.tabs(
        [
            "Overview",
            "Live Swarm Studio",
            "Pareto & Multi-Objective",
            "Swarm Comparison",
        ]
    )

    # =======================================================================
    # TAB 1: Overview (Clean, Minimalist)
    # =======================================================================
    with tab_overview:
        if dataset_error is not None or dataset is None or baseline_metrics is None:
            st.error("Unable to load `phishing.csv`.")
            st.code(dataset_error or DOWNLOAD_INSTRUCTIONS, language="text")
            st.info("Place `phishing.csv` in your project directory and press **R** to reload.")
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                _render_kpi_card(
                    "Active Dataset",
                    f"{dataset.sample_size_used:,}",
                    badge_text=f"of {dataset.total_rows_original:,} total",
                    badge_kind="info",
                    accent_color=PALETTE["primary"],
                )
            with k2:
                _render_kpi_card(
                    "Stratified Split",
                    f"{dataset.n_train:,} / {dataset.n_test:,}",
                    badge_text="80% Train · 20% Test",
                    badge_kind="muted",
                    accent_color=PALETTE["slate_700"],
                )
            with k3:
                _render_kpi_card(
                    "Feature Space",
                    f"{dataset.n_features} bits",
                    badge_text="2³⁰ − 1 subsets",
                    badge_kind="teal",
                    accent_color=PALETTE["teal"],
                )
            with k4:
                _render_kpi_card(
                    "All-30 Accuracy",
                    f"{baseline_metrics['accuracy'] * 100:.2f}%",
                    badge_text=f"F1 {baseline_metrics['f1_score'] * 100:.2f}%",
                    badge_kind="good",
                    accent_color=PALETTE["emerald"],
                )
            with k5:
                _render_kpi_card(
                    "All-30 Fitness",
                    f"{baseline_metrics['best_fitness']:.4f}",
                    badge_text=f"α = {alpha:.2f} · {baseline_metrics['runtime_sec']:.3f}s",
                    badge_kind="muted",
                    accent_color=PALETTE["violet"],
                )

            st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

            c_left, c_right = st.columns([1.0, 1.15], gap="medium")
            with c_left:
                with st.container(border=True):
                    _render_section_header(
                        "Class Distribution",
                        "Stratified binary target balance after mapping UCI {-1, 1} → {0, 1}.",
                    )
                    st.plotly_chart(
                        make_class_donut_plotly(dataset.class_distribution),
                        theme=None,
                        config={"displayModeBar": False},
                    )

            with c_right:
                with st.container(border=True):
                    _render_section_header(
                        "No-Feature-Selection Benchmark (All 30 Features)",
                        f"Deterministic baseline evaluated with {SUPPORTED_CLASSIFIERS[classifier_name]}.",
                    )
                    base_tbl = pd.DataFrame(
                        [
                            {"Metric": "Classification Accuracy", "Score": f"{baseline_metrics['accuracy'] * 100:.2f}%", "Notes": "Primary detection quality"},
                            {"Metric": "F1-Score", "Score": f"{baseline_metrics['f1_score'] * 100:.2f}%", "Notes": "Balanced precision & recall"},
                            {"Metric": "Precision", "Score": f"{baseline_metrics['precision'] * 100:.2f}%", "Notes": "Low false-positive rate"},
                            {"Metric": "Recall", "Score": f"{baseline_metrics['recall'] * 100:.2f}%", "Notes": "Phishing capture rate"},
                            {"Metric": "Active Features", "Score": f"{baseline_metrics['num_features']} / {dataset.n_features}", "Notes": "0.0% dimensionality reduction"},
                            {"Metric": f"Objective Cost f(x) (α={alpha:.2f})", "Score": f"{baseline_metrics['best_fitness']:.4f}", "Notes": "Benchmark to beat"},
                            {"Metric": "Classifier Runtime", "Score": f"{baseline_metrics['runtime_sec']:.4f} s", "Notes": "Single train + test pass"},
                        ]
                    )
                    st.dataframe(base_tbl, hide_index=True, height=286)

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        # 4-Algorithm Group Architecture Cards
        _render_section_header(
            "Group Swarm Intelligence Modules (Shared Evaluation Pipeline)",
            "All four algorithms evaluate masks through core.py for fair head-to-head benchmarking.",
        )
        algo_cols = st.columns(4, gap="medium")
        for col, code in zip(algo_cols, algo_codes):
            p = plugins[code]
            badge_cls = "badge-good" if p.is_implemented else "badge-amber"
            badge_txt = "Implemented" if p.is_implemented else "Teammate Slot"
            border_top = p.accent_color if p.is_implemented else "#CBD5E1"
            with col:
                st.markdown(
                    f"""
                    <div class="algo-card" style="border-top:3px solid {border_top};">
                        <div class="algo-card-top">
                            <span class="algo-code">{html.escape(p.code)}</span>
                            <span class="kpi-badge {badge_cls}">{badge_txt}</span>
                        </div>
                        <div class="algo-name">{html.escape(p.full_name)}</div>
                        <div class="algo-desc">{html.escape(p.mechanism_summary)}</div>
                        <div class="algo-meta">{html.escape(p.filename)} · {html.escape(p.function_name)}()</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        # 3-Phase ABC Architecture Cards
        _render_section_header(
            "Binary Artificial Bee Colony (ABC) — Three-Phase Foraging Cycle",
            "Completed individual module: decentralized local refinement paired with scout restarts.",
        )
        p1, p2, p3 = st.columns(3, gap="medium")
        with p1:
            st.markdown(
                """
                <div class="phase-card">
                    <span class="phase-num" style="background:#EFF6FF;color:#1D4ED8;">PHASE 01</span>
                    <div class="phase-title">Employed Bee Exploration</div>
                    <p class="phase-body">
                        Each employed bee perturbs its food source toward a random partner <em>k ≠ i</em>,
                        re-binarizes modified bits via Sigmoid, and retains improvements via greedy selection.
                    </p>
                    <span class="mono-chip">v_ij = x_ij + φ(x_ij − x_kj)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                """
                <div class="phase-card">
                    <span class="phase-num" style="background:#F0FDFA;color:#0F766E;">PHASE 02</span>
                    <div class="phase-title">Onlooker Bee Exploitation</div>
                    <p class="phase-body">
                        Minimization costs convert to nectar quality so roulette-wheel selection directs
                        more onlooker searches toward high-performing feature subsets.
                    </p>
                    <span class="mono-chip">fit_i = 1 / (1 + f_i) · p_i = fit_i / Σfit</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p3:
            st.markdown(
                """
                <div class="phase-card">
                    <span class="phase-num" style="background:#FFF1F2;color:#BE123C;">PHASE 03</span>
                    <div class="phase-title">Scout Bee Stagnation Escape</div>
                    <p class="phase-body">
                        Any food source that fails to improve for <code>limit</code> consecutive trials is
                        abandoned and randomly reinitialized in [-4, 4]³⁰ to escape local optima.
                    </p>
                    <span class="mono-chip">if trial[i] ≥ limit → reinitialize(i)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if dataset is not None and preview_df is not None:
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            with st.expander("Inspect Raw Dataset Sample (First 12 Rows) & Feature List"):
                st.dataframe(preview_df, hide_index=True)
                _render_feature_chips(dataset.feature_names, show_excluded=False)

    # =======================================================================
    # TAB 2: Live Swarm Studio (Supports ABC + Teammate PSO / ACO / FA Slots)
    # =======================================================================
    with tab_runner:
        if dataset_error is not None or dataset is None or baseline_metrics is None:
            st.warning("Place `phishing.csv` in your project directory to run live swarm optimization.")
        elif not active_plugin.is_implemented:
            _render_teammate_placeholder(
                plugin=active_plugin,
                wired_params={
                    "population_size": population_size,
                    "max_iter": max_iter,
                    "alpha": alpha,
                    "seed": seed,
                    "classifier": classifier_name,
                    **algo_specific_kwargs,
                },
            )
        else:
            with st.container(border=True):
                c_info, c_btn = st.columns([2.2, 1.0], vertical_alignment="center")
                with c_info:
                    _render_section_header(
                        f"Live {active_plugin.code} Runner — {active_plugin.full_name}",
                        (
                            f"Classifier: {clf_short} · {dataset.sample_size_used:,} rows · "
                            f"Pop {population_size} · {max_iter} iter · α = {alpha:.2f} · Seed {seed}"
                        ),
                    )
                with c_btn:
                    run_clicked = st.button(
                        f"Run {active_plugin.code} Optimization",
                        type="primary",
                        width="stretch",
                    )

            if "live_runs" not in st.session_state:
                st.session_state["live_runs"] = {}

            if run_clicked:
                progress_bar = st.progress(0.0, text=f"Initializing {active_plugin.code} swarm...")
                evaluator = FeatureSelectionEvaluator(
                    data=dataset,
                    classifier_name=classifier_name,
                    alpha=alpha,
                )

                def _on_progress(
                    curr_iter: int,
                    total_iters: int,
                    best_fit: float,
                    best_acc: float,
                    best_nf: int,
                ) -> None:
                    progress_bar.progress(
                        min(curr_iter / max(total_iters, 1), 1.0),
                        text=(
                            f"{active_plugin.code} · Iteration {curr_iter}/{total_iters}  ·  "
                            f"Best Fitness: {best_fit:.4f}  ·  "
                            f"Accuracy: {best_acc * 100:.2f}%  ·  "
                            f"Features: {best_nf}/{dataset.n_features}"
                        ),
                    )

                try:
                    raw_res = active_plugin.runner(
                        evaluator=evaluator,
                        population_size=population_size,
                        max_iter=max_iter,
                        alpha=alpha,
                        seed=seed,
                        progress_callback=_on_progress,
                        **algo_specific_kwargs,
                    )
                    validated_res = validate_algorithm_result(
                        raw_res, expected_n_features=dataset.n_features
                    )
                    if "cache_stats" not in validated_res:
                        validated_res["cache_stats"] = evaluator.cache_stats()
                    st.session_state["live_runs"][selected_code] = {
                        "result": validated_res,
                        "baseline": baseline_metrics,
                        "features": dataset.feature_names,
                    }
                except Exception as exc:
                    st.error(f"Error running `{active_plugin.filename}`: {exc}")
                finally:
                    progress_bar.empty()

            run_record = st.session_state["live_runs"].get(selected_code)
            if run_record is None:
                st.info(
                    f"Configure hyperparameters in the sidebar and click **Run {active_plugin.code} Optimization** "
                    "to observe live convergence, feature pruning, and metric deltas against the All-30 baseline."
                )
            else:
                res = run_record["result"]
                base = run_record["baseline"]
                all_feat_names: List[str] = run_record["features"]
                n_total = len(all_feat_names)
                reduction_pct = (1.0 - res["num_features"] / n_total) * 100.0
                acc_delta = (res["accuracy"] - base["accuracy"]) * 100.0
                f1_delta = (res["f1_score"] - base["f1_score"]) * 100.0
                fit_delta = res["best_fitness"] - base["best_fitness"]
                cache_hit_pct = res.get("cache_stats", {}).get("hit_rate", 0.0) * 100.0
                extra_sub = (
                    f"{res['scout_resets']} scouts" if "scout_resets" in res else f"{len(res['evaluated_solutions']):,} evals"
                )

                st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    _render_kpi_card(
                        "Test Accuracy",
                        f"{res['accuracy'] * 100:.2f}%",
                        badge_text=f"{acc_delta:+.2f}% vs All 30",
                        badge_kind="good" if acc_delta >= 0 else "bad",
                        accent_color=PALETTE["emerald"],
                    )
                with m2:
                    _render_kpi_card(
                        "F1-Score",
                        f"{res['f1_score'] * 100:.2f}%",
                        badge_text=f"{f1_delta:+.2f}% vs All 30",
                        badge_kind="good" if f1_delta >= 0 else "bad",
                        accent_color=PALETTE["primary"],
                    )
                with m3:
                    _render_kpi_card(
                        "Selected Features",
                        f"{res['num_features']} / {n_total}",
                        badge_text=f"-{reduction_pct:.1f}% lighter",
                        badge_kind="teal",
                        accent_color=PALETTE["teal"],
                    )
                with m4:
                    _render_kpi_card(
                        f"Best Fitness (α={res.get('alpha', alpha):.2f})",
                        f"{res['best_fitness']:.4f}",
                        badge_text=f"{fit_delta:+.4f} vs All 30",
                        badge_kind="good" if fit_delta <= 0 else "bad",
                        accent_color=PALETTE["violet"],
                    )
                with m5:
                    _render_kpi_card(
                        "Optimization Time",
                        f"{res['runtime_sec']:.2f} s",
                        badge_text=f"{cache_hit_pct:.0f}% cache hit",
                        badge_kind="muted",
                        accent_color=PALETTE["slate_700"],
                        subtext=extra_sub,
                    )

                st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

                c_conv, c_feat = st.columns([1.25, 1.0], gap="medium")
                with c_conv:
                    with st.container(border=True):
                        st.plotly_chart(
                            make_live_convergence_plotly(
                                convergence_curve=res["convergence_curve"],
                                baseline_fitness=base["best_fitness"],
                                alpha=float(res.get("alpha", alpha)),
                                algo_code=selected_code,
                            ),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )
                        st.caption(
                            f"Precision: **{res['precision'] * 100:.2f}%** · "
                            f"Recall: **{res['recall'] * 100:.2f}%** · "
                            f"Unique Subsets Explored: **{len(res['evaluated_solutions']):,}**"
                        )

                with c_feat:
                    with st.container(border=True):
                        _render_section_header(
                            f"Selected Feature Subset ({res['num_features']} of {n_total})",
                            f"Active phishing indicators retained by {selected_code} vs. pruned features.",
                        )
                        _render_feature_chips(
                            selected_features=res["selected_features"],
                            all_features=all_feat_names,
                            show_excluded=True,
                        )

                st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
                with st.expander("Binary Vector Encoding, Full Feature Table & JSON Export"):
                    st.code(
                        f"30-bit Binary Mask: {''.join(str(b) for b in res['best_mask'])}",
                        language="text",
                    )
                    mask_df = pd.DataFrame(
                        {
                            "Index": list(range(1, n_total + 1)),
                            "Feature Name": all_feat_names,
                            "Bit": res["best_mask"],
                            "Decision": ["Selected" if b == 1 else "Pruned" for b in res["best_mask"]],
                        }
                    ).sort_values(by=["Bit", "Index"], ascending=[False, True])
                    st.dataframe(mask_df, hide_index=True, height=300)

                    export_payload = {k: v for k, v in res.items() if k != "evaluated_solutions"}
                    st.download_button(
                        label=f"Download {selected_code} Run Summary (JSON)",
                        data=json.dumps(export_payload, indent=2),
                        file_name=f"{selected_code.lower()}_live_alpha_{res.get('alpha', alpha):.2f}_seed_{res.get('seed', seed)}.json",
                        mime="application/json",
                    )

    # =======================================================================
    # TAB 3: Pareto & Multi-Objective Explorer
    # =======================================================================
    with tab_pareto:
        source_mode = st.radio(
            "Analysis source",
            options=["Saved Lab Results (results/*_summary.json)", f"Live Multi-Objective Sweep ({selected_code})"],
            index=0,
            horizontal=True,
        )

        if source_mode.startswith("Saved"):
            saved_summaries = load_algorithm_summaries(_PROJECT_DIR / "results")
            if not saved_summaries:
                with st.container(border=True):
                    _render_section_header(
                        "No Saved Experiment Summary Found Yet",
                        "Generate 5-seed Lab Report results via CLI, or switch to Live Multi-Objective Sweep above.",
                    )
                    st.code("python run_abc_experiments.py", language="powershell")
            else:
                summary_by_algo = {str(s["algorithm"]).upper(): s for s in saved_summaries}
                chosen_saved_algo = (
                    st.selectbox(
                        "Inspect saved summary for algorithm",
                        options=list(summary_by_algo.keys()),
                        index=0,
                    )
                    if len(summary_by_algo) > 1
                    else list(summary_by_algo.keys())[0]
                )
                summary = summary_by_algo[chosen_saved_algo]
                cfg = summary.get("config", {})
                mo_summary = summary.get("multiobjective_summary", [])
                pareto_front = summary.get("pareto_front", [])
                all_feat_base = summary.get("all_features_baseline", {})
                feat_freq = summary.get("feature_selection_frequency", [])
                total_feat = int(cfg.get("total_features", 30))

                st.caption(
                    f"Loaded `{summary.get('_source_file', '')}` · Algorithm: `{chosen_saved_algo}` · "
                    f"Classifier: `{cfg.get('classifier')}` · Rows: `{cfg.get('rows_used', 'N/A')}` · "
                    f"Seeds: `{cfg.get('seeds')}`"
                )

                if mo_summary:
                    with st.container(border=True):
                        _render_section_header(
                            f"{chosen_saved_algo} Multi-Objective Trade-off Table (Mean ± Std)",
                            "Effect of weighting accuracy (α) against dimensionality reduction (1 − α).",
                        )
                        mo_df = pd.DataFrame(
                            [
                                {
                                    "α Weight": f"{r['alpha']:.2f}",
                                    "Accuracy (%)": f"{r['accuracy_mean'] * 100:.2f} ± {r['accuracy_std'] * 100:.2f}",
                                    "F1-Score (%)": f"{r['f1_score_mean'] * 100:.2f} ± {r['f1_score_std'] * 100:.2f}",
                                    "Selected Features": f"{r['num_features_mean']:.1f} ± {r['num_features_std']:.1f}",
                                    "Reduction (%)": f"{r['feature_reduction_pct_mean']:.1f}%",
                                    "Best Fitness": f"{r['best_fitness_mean']:.4f}",
                                    "Runtime (s)": f"{r['runtime_sec_mean']:.2f} ± {r['runtime_sec_std']:.2f}",
                                }
                                for r in mo_summary
                            ]
                        )
                        st.dataframe(mo_df, hide_index=True)

                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                c_pf, c_insp = st.columns([1.35, 1.0], gap="medium")
                with c_pf:
                    with st.container(border=True):
                        st.plotly_chart(
                            make_pareto_plotly(
                                evaluated_solutions=[],
                                pareto_front=pareto_front,
                                all_features_acc=float(all_feat_base.get("accuracy", 0.0)),
                                total_features=total_feat,
                                alpha_points=mo_summary,
                                title=f"Saved Experiment Pareto Frontier ({chosen_saved_algo})",
                            ),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )

                with c_insp:
                    with st.container(border=True):
                        _render_section_header(
                            "Pareto Operating Point Inspector",
                            "Slide along the non-dominated frontier to pick a deployment trade-off.",
                        )
                        if pareto_front:
                            pf_options = list(range(len(pareto_front)))
                            chosen_idx = st.select_slider(
                                "Non-dominated solution",
                                options=pf_options,
                                value=min(len(pf_options) - 1, len(pf_options) // 2),
                                format_func=lambda idx: (
                                    f"{pareto_front[idx]['num_features']} feat · "
                                    f"{pareto_front[idx]['accuracy'] * 100:.2f}%"
                                ),
                            )
                            pt = pareto_front[chosen_idx]
                            red_val = pt.get(
                                "feature_reduction_pct",
                                (1.0 - pt["num_features"] / total_feat) * 100.0,
                            )
                            i1, i2, i3 = st.columns(3)
                            with i1:
                                _render_kpi_card("Accuracy", f"{pt['accuracy'] * 100:.2f}%", accent_color=PALETTE["emerald"])
                            with i2:
                                _render_kpi_card("F1-Score", f"{pt['f1_score'] * 100:.2f}%", accent_color=PALETTE["primary"])
                            with i3:
                                _render_kpi_card(
                                    "Features",
                                    f"{pt['num_features']}/{total_feat}",
                                    badge_text=f"-{red_val:.1f}%",
                                    badge_kind="teal",
                                    accent_color=PALETTE["teal"],
                                )
                            st.markdown(
                                "<div style='font-size:0.74rem;font-weight:700;color:#64748B;"
                                "text-transform:uppercase;letter-spacing:0.05em;margin-top:0.85rem;'>"
                                "Selected Features at This Operating Point</div>",
                                unsafe_allow_html=True,
                            )
                            _render_feature_chips(pt.get("selected_features", []), show_excluded=False)
                        else:
                            st.info("No Pareto front points saved in summary JSON.")

                if feat_freq:
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.plotly_chart(
                            make_feature_frequency_plotly(feat_freq),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )

        else:
            if dataset_error is not None or dataset is None or baseline_metrics is None:
                st.warning("Load `phishing.csv` to run a live multi-objective sweep.")
            elif not active_plugin.is_implemented:
                _render_teammate_placeholder(
                    plugin=active_plugin,
                    wired_params={
                        "alphas": DEFAULT_ALPHAS,
                        "population_size": population_size,
                        "max_iter": max_iter,
                        "seed": seed,
                        **algo_specific_kwargs,
                    },
                )
            else:
                with st.container(border=True):
                    c_a, c_go = st.columns([2.4, 1.0], vertical_alignment="bottom")
                    with c_a:
                        selected_alphas = st.multiselect(
                            "Select α trade-off weights to evaluate",
                            options=[1.0, 0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60],
                            default=DEFAULT_ALPHAS,
                        )
                    with c_go:
                        sweep_clicked = st.button(
                            f"Run Live {selected_code} Sweep",
                            type="primary",
                            width="stretch",
                            disabled=not selected_alphas,
                        )

                if "live_mo_sweeps" not in st.session_state:
                    st.session_state["live_mo_sweeps"] = {}

                if sweep_clicked:
                    sweep_alphas = sorted(selected_alphas, reverse=True)
                    prog = st.progress(0.0, text=f"Starting live {selected_code} multi-objective sweep...")
                    shared_eval = FeatureSelectionEvaluator(
                        data=dataset,
                        classifier_name=classifier_name,
                        alpha=sweep_alphas[0],
                    )
                    sweep_rows: List[Dict[str, Any]] = []
                    pooled_solutions: Dict[tuple[int, ...], Dict[str, Any]] = {}

                    for idx, a_val in enumerate(sweep_alphas):
                        prog.progress(
                            idx / len(sweep_alphas),
                            text=f"{selected_code} · Evaluating α = {a_val:.2f} ({idx + 1}/{len(sweep_alphas)})...",
                        )
                        raw_res = active_plugin.runner(
                            evaluator=shared_eval,
                            population_size=population_size,
                            max_iter=max_iter,
                            alpha=a_val,
                            seed=seed,
                            **algo_specific_kwargs,
                        )
                        res = validate_algorithm_result(raw_res, expected_n_features=dataset.n_features)
                        sweep_rows.append(
                            {
                                "alpha": a_val,
                                "accuracy": res["accuracy"],
                                "f1_score": res["f1_score"],
                                "precision": res["precision"],
                                "recall": res["recall"],
                                "num_features": res["num_features"],
                                "feature_reduction_pct": (1.0 - res["num_features"] / dataset.n_features) * 100.0,
                                "best_fitness": res["best_fitness"],
                                "runtime_sec": res["runtime_sec"],
                                "selected_features": res["selected_features"],
                            }
                        )
                        for sol in res["evaluated_solutions"]:
                            mkey = tuple(int(b) for b in sol["mask"])
                            if mkey not in pooled_solutions:
                                pooled_solutions[mkey] = sol

                    prog.empty()
                    all_evals = list(pooled_solutions.values())
                    pf = extract_pareto_front(all_evals, deduplicate_objectives=True)
                    for p in pf:
                        p["selected_features"] = shared_eval.mask_to_feature_names(p["mask"])

                    st.session_state["live_mo_sweeps"][selected_code] = {
                        "rows": sweep_rows,
                        "all_evals": all_evals,
                        "pareto_front": pf,
                        "baseline_acc": baseline_metrics["accuracy"],
                        "n_features": dataset.n_features,
                    }

                mo_data = st.session_state["live_mo_sweeps"].get(selected_code)
                if mo_data is not None:
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    with st.container(border=True):
                        _render_section_header(
                            f"Live {selected_code} Multi-Objective Sweep Summary",
                            "Single-seed live exploration across selected α trade-off weights.",
                        )
                        rows_df = pd.DataFrame(
                            [
                                {
                                    "α Weight": f"{r['alpha']:.2f}",
                                    "Accuracy (%)": f"{r['accuracy'] * 100.0:.2f}%",
                                    "F1-Score (%)": f"{r['f1_score'] * 100.0:.2f}%",
                                    "Selected Features": f"{r['num_features']} / {mo_data['n_features']}",
                                    "Reduction (%)": f"{r['feature_reduction_pct']:.1f}%",
                                    "Best Fitness": f"{r['best_fitness']:.4f}",
                                    "Runtime (s)": f"{r['runtime_sec']:.2f}",
                                }
                                for r in mo_data["rows"]
                            ]
                        )
                        st.dataframe(rows_df, hide_index=True)

                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    c1, c2 = st.columns([1.35, 1.0], gap="medium")
                    with c1:
                        with st.container(border=True):
                            st.plotly_chart(
                                make_pareto_plotly(
                                    evaluated_solutions=mo_data["all_evals"],
                                    pareto_front=mo_data["pareto_front"],
                                    all_features_acc=mo_data["baseline_acc"],
                                    total_features=mo_data["n_features"],
                                    alpha_points=mo_data["rows"],
                                    title=f"Live {selected_code} Explored Subsets & Pareto Front",
                                ),
                                theme=None,
                                config=PLOTLY_CONFIG,
                            )

                    with c2:
                        with st.container(border=True):
                            pf = mo_data["pareto_front"]
                            _render_section_header(
                                f"Pareto-Optimal Subsets ({len(pf)} points)",
                                "Inspect the exact feature subset along the live Pareto frontier.",
                            )
                            if pf:
                                chosen = st.select_slider(
                                    "Operating point",
                                    options=list(range(len(pf))),
                                    value=min(len(pf) - 1, len(pf) // 2),
                                    format_func=lambda i: f"{pf[i]['num_features']} feat · {pf[i]['accuracy'] * 100:.2f}%",
                                )
                                pt = pf[chosen]
                                red = (1.0 - pt["num_features"] / mo_data["n_features"]) * 100.0
                                s1, s2 = st.columns(2)
                                with s1:
                                    _render_kpi_card("Accuracy", f"{pt['accuracy'] * 100:.2f}%", accent_color=PALETTE["emerald"])
                                with s2:
                                    _render_kpi_card(
                                        "Features",
                                        f"{pt['num_features']}/{mo_data['n_features']}",
                                        badge_text=f"-{red:.1f}%",
                                        badge_kind="teal",
                                        accent_color=PALETTE["teal"],
                                    )
                                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
                                _render_feature_chips(pt["selected_features"], show_excluded=False)

    # =======================================================================
    # TAB 4: Swarm Comparison (PSO / ACO / ABC / FA — Offline + Live H2H)
    # =======================================================================
    with tab_compare:
        _render_section_header(
            "Group Benchmark: ABC vs. PSO vs. ACO vs. Firefly Algorithm",
            "Combines live plug-in code modules (abc.py, pso.py, aco.py, fa.py) and saved 5-seed summaries (results/*_summary.json).",
        )

        results_dir = _PROJECT_DIR / "results"
        summaries = load_algorithm_summaries(results_dir)
        detected_summaries = {str(s.get("algorithm", "")).upper(): s for s in summaries}

        # Unified 4-Algorithm Readiness Matrix (Code Module + Saved Lab JSON)
        status_cols = st.columns(4, gap="medium")
        for col, code in zip(status_cols, algo_codes):
            p = plugins[code]
            has_json = code in detected_summaries
            code_badge = (
                '<span class="kpi-badge badge-good">Code Ready</span>'
                if p.is_implemented
                else '<span class="kpi-badge badge-amber">Code Pending</span>'
            )
            json_badge = (
                '<span class="kpi-badge badge-teal">JSON Loaded</span>'
                if has_json
                else '<span class="kpi-badge badge-muted">No JSON</span>'
            )
            border_top = p.accent_color if (p.is_implemented or has_json) else "#CBD5E1"
            with col:
                st.markdown(
                    f"""
                    <div class="algo-card" style="border-top:3px solid {border_top};">
                        <div class="algo-card-top">
                            <span class="algo-code">{html.escape(code)}</span>
                            <span class="algo-meta">{html.escape(p.filename)}</span>
                        </div>
                        <div class="algo-name">{html.escape(p.full_name)}</div>
                        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:0.45rem;">
                            {code_badge}{json_badge}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        cmp_mode = st.radio(
            "Comparison mode",
            options=["Saved 5-Seed Benchmarks (results/*_summary.json)", "Live Head-to-Head Run"],
            index=0,
            horizontal=True,
        )

        if cmp_mode.startswith("Saved"):
            if not summaries:
                st.warning(
                    "No algorithm summary JSON files found in `results/` yet. "
                    "Run `python run_abc_experiments.py` to generate `results/abc_summary.json`, "
                    "and have teammates save `results/pso_summary.json`, `results/aco_summary.json`, and `results/fa_summary.json`."
                )
            else:
                with st.container(border=True):
                    _render_section_header(
                        "Baseline Performance Matrix (α = 1.0, Mean ± Std)",
                        "Head-to-head metrics evaluated on the identical stratified 80/20 UCI phishing split.",
                    )
                    comp_rows: List[Dict[str, Any]] = []
                    ref_base = summaries[0].get("all_features_baseline")
                    if ref_base:
                        comp_rows.append(
                            {
                                "Algorithm": "All 30 Features (No FS)",
                                "Accuracy (%)": f"{ref_base['accuracy'] * 100:.2f}%",
                                "F1-Score (%)": f"{ref_base['f1_score'] * 100:.2f}%",
                                "Selected Features": f"{ref_base['num_features']}",
                                "Reduction (%)": "0.0%",
                                "Runtime (s)": f"{ref_base['runtime_sec']:.4f}",
                                "Source": "Reference",
                            }
                        )

                    for s in summaries:
                        b = s.get("baseline_summary", {})
                        tot_f = int(s.get("config", {}).get("total_features", 30))
                        nf_m = float(b.get("num_features_mean", tot_f))
                        red_m = float(b.get("feature_reduction_pct_mean", (1.0 - nf_m / tot_f) * 100.0))
                        comp_rows.append(
                            {
                                "Algorithm": f"{s.get('algorithm')} — {s.get('full_name', '')}".strip(" —"),
                                "Accuracy (%)": f"{b.get('accuracy_mean', 0) * 100:.2f} ± {b.get('accuracy_std', 0) * 100:.2f}",
                                "F1-Score (%)": f"{b.get('f1_score_mean', 0) * 100:.2f} ± {b.get('f1_score_std', 0) * 100:.2f}",
                                "Selected Features": f"{nf_m:.1f} ± {b.get('num_features_std', 0):.1f}",
                                "Reduction (%)": f"{red_m:.1f}%",
                                "Runtime (s)": f"{b.get('runtime_sec_mean', 0):.2f} ± {b.get('runtime_sec_std', 0):.2f}",
                                "Source": s.get("_source_file", ""),
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), hide_index=True)

                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                c_left, c_right = st.columns(2, gap="medium")
                with c_left:
                    with st.container(border=True):
                        st.plotly_chart(
                            make_comparison_convergence_plotly(summaries),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )
                with c_right:
                    with st.container(border=True):
                        st.plotly_chart(
                            make_comparison_pareto_plotly(summaries),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )

                mo_comp_rows: List[Dict[str, Any]] = []
                for s in summaries:
                    algo_code = s.get("algorithm", "Unknown")
                    for mrow in s.get("multiobjective_summary", []):
                        mo_comp_rows.append(
                            {
                                "Algorithm": algo_code,
                                "α": f"{mrow['alpha']:.2f}",
                                "Accuracy (%)": f"{mrow['accuracy_mean'] * 100:.2f} ± {mrow['accuracy_std'] * 100:.2f}",
                                "F1-Score (%)": f"{mrow['f1_score_mean'] * 100:.2f} ± {mrow['f1_score_std'] * 100:.2f}",
                                "Features": f"{mrow['num_features_mean']:.1f} ± {mrow['num_features_std']:.1f}",
                                "Reduction (%)": f"{mrow.get('feature_reduction_pct_mean', 0.0):.1f}%",
                            }
                        )
                if mo_comp_rows:
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    with st.container(border=True):
                        _render_section_header(
                            "Multi-Objective Trade-off Matrix Across Algorithms",
                            "Comparison of accuracy and feature sparsity across α ∈ {1.0, 0.99, 0.90, 0.80, 0.70}.",
                        )
                        st.dataframe(pd.DataFrame(mo_comp_rows), hide_index=True)

        else:
            if dataset_error is not None or dataset is None or baseline_metrics is None:
                st.warning("Load `phishing.csv` to run a live head-to-head comparison.")
            else:
                with st.container(border=True):
                    c_sel, c_go = st.columns([2.2, 1.0], vertical_alignment="bottom")
                    with c_sel:
                        chosen_live_algos = st.multiselect(
                            "Implemented algorithms to compare live",
                            options=ready_codes,
                            default=ready_codes,
                            help="Additional algorithms (PSO, ACO, FA) appear automatically once `IS_IMPLEMENTED = True`.",
                        )
                    with c_go:
                        h2h_clicked = st.button(
                            "Run Live Head-to-Head",
                            type="primary",
                            width="stretch",
                            disabled=not chosen_live_algos,
                        )
                    if len(ready_codes) < 4:
                        pending_names = [c for c in algo_codes if c not in ready_codes]
                        st.caption(
                            f"Currently implemented: {', '.join(ready_codes)}. "
                            f"Pending teammate modules: {', '.join(pending_names)} "
                            "(implement their files and set `IS_IMPLEMENTED = True` to include them here)."
                        )

                if h2h_clicked:
                    prog = st.progress(0.0, text="Running live head-to-head benchmark...")
                    h2h_results: Dict[str, Dict[str, Any]] = {}
                    for idx, code in enumerate(chosen_live_algos):
                        prog.progress(
                            idx / len(chosen_live_algos),
                            text=f"Running {code} ({idx + 1}/{len(chosen_live_algos)})...",
                        )
                        ev = FeatureSelectionEvaluator(
                            data=dataset,
                            classifier_name=classifier_name,
                            alpha=alpha,
                        )
                        raw_res = plugins[code].runner(
                            evaluator=ev,
                            population_size=population_size,
                            max_iter=max_iter,
                            alpha=alpha,
                            seed=seed,
                        )
                        h2h_results[code] = validate_algorithm_result(
                            raw_res, expected_n_features=dataset.n_features
                        )
                    prog.empty()
                    st.session_state["live_h2h"] = {
                        "results": h2h_results,
                        "baseline": baseline_metrics,
                        "alpha": alpha,
                        "n_features": dataset.n_features,
                    }

                if "live_h2h" in st.session_state:
                    h2h = st.session_state["live_h2h"]
                    h2h_rows = [
                        {
                            "Algorithm": "All 30 Features (No FS)",
                            "Accuracy (%)": f"{h2h['baseline']['accuracy'] * 100:.2f}%",
                            "F1-Score (%)": f"{h2h['baseline']['f1_score'] * 100:.2f}%",
                            "Selected Features": f"{h2h['n_features']} / {h2h['n_features']}",
                            "Reduction (%)": "0.0%",
                            "Best Fitness": f"{h2h['baseline']['best_fitness']:.4f}",
                            "Runtime (s)": f"{h2h['baseline']['runtime_sec']:.4f}",
                        }
                    ]
                    for code, r in h2h["results"].items():
                        red = (1.0 - r["num_features"] / h2h["n_features"]) * 100.0
                        h2h_rows.append(
                            {
                                "Algorithm": f"{code} — {plugins[code].full_name}",
                                "Accuracy (%)": f"{r['accuracy'] * 100:.2f}%",
                                "F1-Score (%)": f"{r['f1_score'] * 100:.2f}%",
                                "Selected Features": f"{r['num_features']} / {h2h['n_features']}",
                                "Reduction (%)": f"{red:.1f}%",
                                "Best Fitness": f"{r['best_fitness']:.4f}",
                                "Runtime (s)": f"{r['runtime_sec']:.2f}",
                            }
                        )
                    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.dataframe(pd.DataFrame(h2h_rows), hide_index=True)
                        st.plotly_chart(
                            make_live_h2h_convergence_plotly(
                                live_results=h2h["results"],
                                baseline_fitness=h2h["baseline"]["best_fitness"],
                                alpha=h2h["alpha"],
                            ),
                            theme=None,
                            config=PLOTLY_CONFIG,
                        )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        with st.expander("Teammate Integration Guide (PSO, ACO & Firefly Algorithm)"):
            st.markdown(
                """
                **Live Dashboard Integration (Zero changes to `app.py`):**
                1. Open your assigned template file: **`pso.py`**, **`aco.py`**, or **`fa.py`**.
                2. Implement `run_pso(...)`, `run_aco(...)`, or `run_fa(...)` using the shared `evaluator` from `core.py`.
                3. Set `IS_IMPLEMENTED = True` at the top of your file and refresh Streamlit — your algorithm will immediately unlock in the **Sidebar**, **Live Swarm Studio**, **Pareto Explorer**, and **Live Head-to-Head Comparison**.

                **Offline 5-Seed Lab Report Comparison:**
                Save your aggregated 5-seed (`seeds = 42..46`) summary JSON to `results/pso_summary.json`,
                `results/aco_summary.json`, or `results/fa_summary.json` matching the schema below:
                """
            )
            st.json(build_teammate_schema_example())


if __name__ == "__main__":
    main()
