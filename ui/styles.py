"""
Dark-navy & metallic-silver engineering dashboard styling and Plotly theming.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

NAVY_BG = "#080E1A"
CARD_BG = "#0F1A2E"
CARD_BORDER = "rgba(148, 163, 184, 0.22)"
SILVER_TEXT = "#E2E8F0"
MUTED_SILVER = "#94A3B8"
STEEL_CYAN = "#38BDF8"
STEEL_BLUE = "#60A5FA"
EMERALD = "#10B981"
AMBER = "#F59E0B"
CRIMSON = "#F87171"


def inject_custom_css() -> None:
    """Inject premium dark-navy / metallic-silver engineering CSS into Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #E2E8F0;
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
            color: #F8FAFC;
        }

        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .stApp {
            background: radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.08), transparent 40%),
                        radial-gradient(circle at 90% 10%, rgba(148, 163, 184, 0.07), transparent 35%),
                        #080E1A;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1324 0%, #070C17 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }

        .steel-hero {
            background: linear-gradient(135deg, rgba(15, 26, 46, 0.96) 0%, rgba(22, 38, 66, 0.92) 60%, rgba(30, 50, 84, 0.88) 100%);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-left: 4px solid #38BDF8;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
        }

        .steel-hero-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.85rem;
            font-weight: 700;
            background: linear-gradient(90deg, #F8FAFC 0%, #CBD5E1 55%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.35rem 0;
        }

        .steel-hero-sub {
            color: #CBD5E1;
            font-size: 0.98rem;
            line-height: 1.5;
            margin: 0;
        }

        .kpi-card {
            background: linear-gradient(160deg, rgba(15, 26, 46, 0.95), rgba(11, 19, 36, 0.95));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 1.0rem 1.15rem;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.35);
            height: 100%;
        }

        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }

        .kpi-delta {
            font-size: 0.80rem;
            color: #38BDF8;
            margin-top: 0.3rem;
        }

        .steel-card {
            background: rgba(15, 26, 46, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
        }

        .badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }

        .badge-verified {
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }

        .badge-record {
            background: rgba(56, 189, 248, 0.14);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.40);
        }

        .badge-warn {
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }

        .badge-danger {
            background: rgba(248, 113, 113, 0.15);
            color: #FCA5A5;
            border: 1px solid rgba(248, 113, 113, 0.42);
        }

        .sector-card {
            background: linear-gradient(145deg, rgba(15, 26, 46, 0.92), rgba(10, 18, 34, 0.96));
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }

        .disclaimer-box {
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-left: 4px solid #F59E0B;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            font-size: 0.88rem;
            color: #FDE68A;
            margin: 0.75rem 0;
        }

        .stButton > button {
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.30);
            font-weight: 600;
            transition: all 0.18s ease;
        }

        .stButton > button:hover {
            border-color: #38BDF8;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.22);
        }

        @media (max-width: 768px) {
            .steel-hero-title {
                font-size: 1.4rem;
            }
            .kpi-value {
                font-size: 1.3rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge_text: str | None = None) -> None:
    """Render an engineering-themed header banner."""
    badge_html = (
        f'<div style="margin-bottom:0.45rem;"><span class="badge badge-record">{badge_text}</span></div>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="steel-hero">
            {badge_html}
            <div class="steel-hero-title">{title}</div>
            <p class="steel-hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a metallic KPI summary card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_steel_theme(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    """Apply consistent dark-navy & metallic-silver styling to Plotly figures."""
    layout_kwargs: dict = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(15, 26, 46, 0.55)",
        "plot_bgcolor": "rgba(8, 14, 26, 0.75)",
        "font": {"family": "Inter, sans-serif", "color": "#E2E8F0", "size": 12},
        "height": height,
        "margin": {"l": 48, "r": 24, "t": 54 if title else 28, "b": 48},
        "xaxis": {"gridcolor": "rgba(148, 163, 184, 0.14)", "zerolinecolor": "rgba(148, 163, 184, 0.25)"},
        "yaxis": {"gridcolor": "rgba(148, 163, 184, 0.14)", "zerolinecolor": "rgba(148, 163, 184, 0.25)"},
        "legend": {"bgcolor": "rgba(8, 14, 26, 0.6)", "bordercolor": "rgba(148, 163, 184, 0.2)", "borderwidth": 1},
    }
    if title:
        layout_kwargs["title"] = {"text": title, "font": {"family": "Space Grotesk, sans-serif", "size": 16, "color": "#F8FAFC"}}
    fig.update_layout(**layout_kwargs)
    return fig
