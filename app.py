"""
Nexus SP500 – Cinematic Trading Terminal
Run:  streamlit run app.py
"""

from __future__ import annotations

import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from data_manager import DataManager
from models.technicals import add_all_indicators, compute_technical_score, get_vix_trend
from models.sentiment_engine import score_headlines, aggregate_sentiment
from models.signal_engine import calculate_entry_point, Direction

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Nexus SP500 · Terminal",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ═══════════════════════════════════════════════════════════════════════════════
#  THEME INJECTION
# ═══════════════════════════════════════════════════════════════════════════════

CSS_PATH = Path(__file__).parent / "styles.css"

def inject_theme():
    css = CSS_PATH.read_text() if CSS_PATH.exists() else ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# ── Design tokens (mirrored for Python use) ───────────────────────────────────
BUY       = "#00FF41"
SELL      = "#FF3B3B"
NEUTRAL   = "#F0B232"
ACCENT    = "#5865F2"
CYAN      = "#00D4FF"
PURPLE    = "#A855F7"
TEXT      = "#E6EDF3"
TEXT_DIM  = "#484F58"
TEXT_SEC  = "#8B949E"
BG_CARD   = "#12161F"
BG_SEC    = "#161B22"
BORDER    = "#21262D"
MONO      = "'JetBrains Mono', 'SF Mono', monospace"

# Plotly base layout
PL = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,17,23,0.9)",
    font=dict(family="Inter, sans-serif", color=TEXT_SEC, size=11),
    margin=dict(l=50, r=16, t=30, b=30),
)

def vc(val):
    """Value → color."""
    return BUY if val > 0 else (SELL if val < 0 else NEUTRAL)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def get_dm():
    return DataManager()

@st.cache_data(ttl=config.CACHE_TTL_PRICE, show_spinner=False)
def load_data():
    return get_dm().fetch_initial_dataset()

@st.cache_data(ttl=config.CACHE_TTL_SECTORS, show_spinner=False)
def load_sectors():
    from data_manager import YFinanceClient
    return YFinanceClient().fetch_sector_quotes()


def _generate_demo_data() -> dict:
    """Generate synthetic demo data when APIs are rate-limited."""
    dates = pd.bdate_range(end=datetime.now(), periods=100)
    np.random.seed(42)
    base = 6800.0
    prices = base + np.cumsum(np.random.randn(100) * 25.0)
    df = pd.DataFrame({
        "open":   prices + np.random.randn(100) * 5.0,
        "high":   prices + abs(np.random.randn(100) * 20.0),
        "low":    prices - abs(np.random.randn(100) * 20.0),
        "close":  prices,
        "volume": np.random.randint(40_000_000, 120_000_000, 100).astype(float),
    }, index=dates)

    vix_prices = 21 + np.cumsum(np.random.randn(100) * 0.5)
    vix = pd.DataFrame({
        "open": vix_prices, "high": vix_prices + 0.5,
        "low": vix_prices - 0.5, "close": vix_prices,
        "volume": np.random.randint(1_000_000, 5_000_000, 100).astype(float),
    }, index=dates)

    macro_dates = pd.date_range(end=datetime.now(), periods=24, freq="MS")
    macro = {
        "nonfarm_payrolls": pd.DataFrame(
            {"nonfarm_payrolls": np.linspace(155_000, 160_000, 24)}, index=macro_dates),
        "unemployment_rate": pd.DataFrame(
            {"unemployment_rate": np.linspace(3.8, 3.5, 24)}, index=macro_dates),
        "fed_funds_rate": pd.DataFrame(
            {"fed_funds_rate": np.linspace(5.25, 4.50, 24)}, index=macro_dates),
    }

    news = pd.DataFrame({
        "title": [
            "Markets rally on strong earnings season",
            "Fed signals potential rate hold at next meeting",
            "Tech sector leads S&P 500 gains",
            "Unemployment claims drop to new lows",
            "Oil prices stabilize amid global demand outlook",
        ],
        "description": [""] * 5,
        "source": ["Reuters", "Bloomberg", "CNBC", "WSJ", "FT"],
        "url": [""] * 5,
        "published_at": pd.date_range(end=datetime.now(), periods=5, freq="D"),
    })

    return {"sp500_daily": df, "vix_daily": vix, "macro": macro, "news": news}


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR – Strategy Settings
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center; padding:24px 0 14px 0;">
            <div style="font-size:1.6rem; font-weight:900; letter-spacing:-0.5px;
                        background:linear-gradient(135deg,{ACCENT},{CYAN});
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;">NEXUS</div>
            <div style="font-size:0.55rem; color:{TEXT_DIM}; letter-spacing:3px;
                        text-transform:uppercase; margin-top:2px;">Strategy Settings</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f'<div class="nx-section">Signal Weights</div>', unsafe_allow_html=True)
        w_t = st.slider("Technicals", 0.0, 1.0, config.WEIGHT_TECHNICALS, 0.05, key="wt")
        w_m = st.slider("Macro", 0.0, 1.0, config.WEIGHT_MACRO, 0.05, key="wm")
        w_s = st.slider("Sentiment", 0.0, 1.0, config.WEIGHT_SENTIMENT, 0.05, key="ws")
        t = w_t + w_m + w_s or 1.0
        config.WEIGHT_TECHNICALS = w_t / t
        config.WEIGHT_MACRO = w_m / t
        config.WEIGHT_SENTIMENT = w_s / t
        st.caption(f"T {config.WEIGHT_TECHNICALS:.0%}  M {config.WEIGHT_MACRO:.0%}  S {config.WEIGHT_SENTIMENT:.0%}")

        st.markdown(f'<div class="nx-section">RSI Thresholds</div>', unsafe_allow_html=True)
        config.RSI_OVERSOLD = st.number_input("Oversold", value=config.RSI_OVERSOLD, key="ros")
        config.RSI_OVERBOUGHT = st.number_input("Overbought", value=config.RSI_OVERBOUGHT, key="rob")

        st.markdown("---")
        if st.button("Refresh All Data", use_container_width=True, type="primary"):
            st.cache_data.clear()
            st.rerun()

        st.markdown(f"""
        <div style="text-align:center; padding:20px 0; color:{TEXT_DIM}; font-size:0.6rem;">
            Nexus SP500 v2.0<br>yFinance · FRED · NewsAPI · FinBERT
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════

def render_header():
    now = datetime.now().strftime("%H:%M:%S")
    st.markdown(f"""
    <div class="nx-header">
        <div style="display:flex; align-items:center;">
            <span class="nx-logo">NEXUS SP500</span>
            <span class="nx-subtitle">Trading Terminal</span>
        </div>
        <div style="display:flex; align-items:center; gap:10px;">
            <span style="width:6px; height:6px; border-radius:50%; background:{BUY};
                         box-shadow:0 0 6px {BUY}; display:inline-block;" class="nx-pulse"></span>
            <span style="font-family:{MONO}; font-size:0.75rem; color:{TEXT_SEC};">LIVE · {now}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  KPI STRIP
# ═══════════════════════════════════════════════════════════════════════════════

def render_kpi_strip(price_df, vix_df, signal):
    lat = price_df.iloc[-1]
    prev = price_df.iloc[-2] if len(price_df) >= 2 else lat
    chg = lat["close"] - prev["close"]
    pct = (chg / prev["close"]) * 100
    vix_val = vix_df.iloc[-1]["close"] if not vix_df.empty else 0
    rsi = lat.get("rsi_14", 0)
    rsi_c = BUY if rsi < 40 else (SELL if rsi > 65 else NEUTRAL)
    sig_c = BUY if signal.direction == Direction.LONG else (SELL if signal.direction == Direction.SHORT else NEUTRAL)
    chg_c = vc(chg)

    dots = ''.join(
        f'<span class="nx-conf-dot nx-conf-{"on" if i < signal.confluence_count else "off"}"></span>'
        for i in range(4)
    )

    st.markdown(f"""
    <div class="nx-kpi-strip">
        <div class="nx-kpi-chip">
            <div><div class="nx-kpi-label">S&amp;P 500</div>
            <div class="nx-kpi-val">{lat['close']:,.2f}</div></div>
            <div style="color:{chg_c}; font-family:{MONO}; font-weight:700; font-size:0.85rem;">
                {'▲' if chg>=0 else '▼'} {pct:+.2f}%</div>
        </div>
        <div class="nx-kpi-chip">
            <div><div class="nx-kpi-label">VIX</div>
            <div class="nx-kpi-val">{vix_val:.2f}</div></div>
        </div>
        <div class="nx-kpi-chip">
            <div><div class="nx-kpi-label">RSI 14</div>
            <div class="nx-kpi-val" style="color:{rsi_c}">{rsi:.1f}</div></div>
        </div>
        <div class="nx-kpi-chip">
            <div><div class="nx-kpi-label">Signal</div>
            <div class="nx-kpi-val" style="color:{sig_c}">
                {signal.direction.value} <span style="font-size:0.75rem;">({signal.strength:+.0f})</span></div></div>
        </div>
        <div class="nx-kpi-chip">
            <div><div class="nx-kpi-label">Confluence</div>
            <div style="margin-top:4px;">{dots}
                <span style="color:{TEXT_SEC}; font-family:{MONO}; font-size:0.7rem; margin-left:4px;">{signal.confluence_count}/4</span>
            </div></div>
        </div>
        <div class="nx-kpi-chip" style="margin-left:auto;">
            <div><div class="nx-kpi-label">Market</div>
            <div class="nx-kpi-val" style="font-size:0.85rem;">
                {'🟢 OPEN' if datetime.now().hour >= 9 and datetime.now().hour < 16 else '🔴 CLOSED'}</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MASTER SIGNAL METER (Radial Gauge + Glow)
# ═══════════════════════════════════════════════════════════════════════════════

def render_signal_meter(signal):
    if signal.direction == Direction.LONG:
        c, glow, icon, card = BUY, "buy", "▲", "nx-card-buy"
    elif signal.direction == Direction.SHORT:
        c, glow, icon, card = SELL, "sell", "▼", "nx-card-sell"
    else:
        c, glow, icon, card = NEUTRAL, "neutral", "◆", "nx-card-neutral"

    dots = ''.join(
        f'<span class="nx-conf-dot nx-conf-{"on" if i < signal.confluence_count else "off"}"></span>'
        for i in range(4)
    )

    # Signal Card
    st.markdown(f"""
    <div class="{card}">
        <div class="nx-signal-master">
            <div class="nx-signal-sub" style="margin-bottom:8px;">Entry Signal</div>
            <div class="nx-signal-direction" style="color:{c};">{icon} {signal.direction.value}</div>
            <div class="nx-signal-strength nx-pulse" style="color:{c}; margin:8px 0;">{signal.strength:+.0f}</div>
            <div class="nx-signal-sub">Signal Strength · -100 to +100</div>
            <div style="margin-top:12px;">{dots}
                <span style="color:{TEXT_SEC}; font-size:0.7rem; margin-left:6px;">{signal.confluence_count}/4 aligned</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Radial gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=signal.strength,
        number={"font": {"size": 28, "family": "JetBrains Mono", "color": c}},
        gauge={
            "axis": {"range": [-100, 100], "tickwidth": 1, "tickcolor": BORDER,
                     "tickfont": {"size": 9, "color": TEXT_DIM}},
            "bar": {"color": c, "thickness": 0.25},
            "bgcolor": BG_CARD,
            "borderwidth": 0,
            "steps": [
                {"range": [-100, -33], "color": "rgba(255,59,59,0.08)"},
                {"range": [-33, 33],   "color": "rgba(240,178,50,0.06)"},
                {"range": [33, 100],   "color": "rgba(0,255,65,0.08)"},
            ],
            "threshold": {"line": {"color": c, "width": 3}, "thickness": 0.85, "value": signal.strength},
        },
    ))
    fig.update_layout(**PL, height=200)
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # Factor decomposition
    st.markdown(f'<div class="nx-section">Factor Decomposition</div>', unsafe_allow_html=True)
    factors = [
        ("Technical", signal.technical_score, CYAN),
        ("Macro", signal.macro_score, PURPLE),
        ("Sentiment", signal.sentiment_score, ACCENT),
        ("VIX Trend", signal.vix_trend * 100, NEUTRAL),
    ]
    html = '<div style="display:flex; gap:8px; flex-wrap:wrap;">'
    for name, val, accent in factors:
        fc = vc(val)
        bw = min(abs(val), 100) / 100 * 85
        html += f"""
        <div class="nx-factor">
            <div class="nx-factor-label">{name}</div>
            <div class="nx-factor-val" style="color:{fc};">{val:+.1f}</div>
            <div class="nx-factor-bar">
                <div class="nx-factor-fill" style="width:{bw}%; background:{fc};
                     float:{'left' if val>=0 else 'right'};"></div>
            </div>
        </div>"""
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

    with st.expander("Signal Reasoning"):
        for r in signal.reasons:
            st.markdown(f"- {r}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PRICE CHART – Interactive Zones
# ═══════════════════════════════════════════════════════════════════════════════

def render_chart(price_df, vix_df, signal):
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.015,
        row_heights=[0.6, 0.2, 0.2],
    )

    # Buy/Sell zone shading based on signal strength
    if signal.strength > 33:
        zone_color = "rgba(0,255,65,0.03)"
        zone_label = "BUY ZONE"
    elif signal.strength < -33:
        zone_color = "rgba(255,59,59,0.03)"
        zone_label = "SELL ZONE"
    else:
        zone_color = None
        zone_label = None

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=price_df.index,
        open=price_df["open"], high=price_df["high"],
        low=price_df["low"], close=price_df["close"],
        name="S&P 500",
        increasing_line_color=BUY, decreasing_line_color=SELL,
        increasing_fillcolor="rgba(0,255,65,0.7)", decreasing_fillcolor="rgba(255,59,59,0.7)",
    ), row=1, col=1)

    # Zone background annotation
    if zone_color:
        fig.add_vrect(
            x0=price_df.index[-20], x1=price_df.index[-1],
            fillcolor=zone_color, line_width=0, row=1, col=1,
        )
        fig.add_annotation(
            x=price_df.index[-10], y=price_df["high"].iloc[-20:].max(),
            text=zone_label,
            font=dict(size=10, color=vc(signal.strength), family="JetBrains Mono"),
            showarrow=False, opacity=0.5, row=1, col=1,
        )

    # EMAs
    for col, color, dash, lbl in [
        ("ema_12", CYAN, None, "EMA 12"),
        ("ema_26", NEUTRAL, None, "EMA 26"),
        ("ema_200", PURPLE, "dot", "EMA 200"),
    ]:
        if col in price_df.columns:
            fig.add_trace(go.Scatter(
                x=price_df.index, y=price_df[col],
                line=dict(width=1, color=color, dash=dash),
                name=lbl, opacity=0.7,
            ), row=1, col=1)

    # VIX overlay – dotted "Fear Level"
    if not vix_df.empty:
        vslice = vix_df.loc[vix_df.index >= price_df.index.min()]
        if not vslice.empty:
            fig.add_trace(go.Scatter(
                x=vslice.index, y=vslice["close"],
                line=dict(width=1.2, color="rgba(168,85,247,0.5)", dash="dot"),
                name="VIX Fear Level", yaxis="y2",
            ), row=1, col=1)

    # RSI
    if "rsi_14" in price_df.columns:
        fig.add_trace(go.Scatter(
            x=price_df.index, y=price_df["rsi_14"],
            line=dict(width=1.5, color=CYAN), name="RSI",
            fill="tozeroy", fillcolor="rgba(0,212,255,0.04)",
        ), row=2, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,59,59,0.05)", line_width=0, row=2, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0,255,65,0.05)", line_width=0, row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,59,59,0.3)", line_width=0.8, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,255,65,0.3)", line_width=0.8, row=2, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="rgba(72,79,88,0.4)", line_width=0.5, row=2, col=1)

    # MACD
    if "macd_line" in price_df.columns:
        fig.add_trace(go.Scatter(
            x=price_df.index, y=price_df["macd_line"],
            line=dict(width=1.2, color=ACCENT), name="MACD",
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=price_df.index, y=price_df["signal_line"],
            line=dict(width=1.2, color=SELL), name="Signal",
        ), row=3, col=1)
        hc = [BUY if v >= 0 else SELL for v in price_df["histogram"]]
        fig.add_trace(go.Bar(
            x=price_df.index, y=price_df["histogram"],
            marker_color=hc, name="Hist", opacity=0.4,
        ), row=3, col=1)

    fig.update_layout(
        **PL, height=620, xaxis_rangeslider_visible=False, showlegend=True,
        legend=dict(orientation="h", y=1.01, x=0.5, xanchor="center",
                    font=dict(size=9, color=TEXT_DIM), bgcolor="rgba(0,0,0,0)"),
    )
    grid_c = "#161B22"
    for i in range(1, 4):
        fig.update_xaxes(gridcolor=grid_c, row=i, col=1)
        fig.update_yaxes(gridcolor=grid_c, row=i, col=1)
    fig.update_yaxes(title_text="Price", title_font=dict(size=9, color=TEXT_DIM), row=1, col=1)
    fig.update_yaxes(title_text="RSI", title_font=dict(size=9, color=TEXT_DIM), row=2, col=1)
    fig.update_yaxes(title_text="MACD", title_font=dict(size=9, color=TEXT_DIM), row=3, col=1)

    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MACRO PANEL – Card-based with Status Icons
# ═══════════════════════════════════════════════════════════════════════════════

def macro_status(delta, inverse=False):
    d = -delta if inverse else delta
    if d > 0: return "BULLISH", BUY, "nx-badge-buy", "▲"
    if d < 0: return "BEARISH", SELL, "nx-badge-sell", "▼"
    return "NEUTRAL", NEUTRAL, "nx-badge-neutral", "—"


def render_macro(macro):
    indicators = [
        ("nonfarm_payrolls",  "Non-Farm Payrolls", "K",  "📊", False),
        ("unemployment_rate", "Unemployment Rate",  "%",  "👤", True),
        ("fed_funds_rate",    "Fed Funds Rate",     "%",  "🏦", False),
    ]

    cols = st.columns(3)
    for idx, (key, label, unit, icon, inverse) in enumerate(indicators):
        df = macro.get(key)
        if df is None or len(df) < 2:
            continue
        latest = df.iloc[-1].values[0]
        prev = df.iloc[-2].values[0]
        delta = latest - prev
        status_label, sc, badge_cls, arrow = macro_status(delta, inverse)

        with cols[idx]:
            st.markdown(f"""
            <div class="nx-macro-card">
                <div class="nx-macro-icon">{icon}</div>
                <div class="nx-macro-title">{label}</div>
                <div class="nx-macro-value">{latest:.2f}<span style="font-size:0.7rem; color:{TEXT_DIM};">{unit}</span></div>
                <div class="nx-macro-delta" style="color:{sc};">{arrow} {delta:+.2f}</div>
                <div style="margin-top:8px;"><span class="nx-badge {badge_cls}">{status_label}</span></div>
            </div>
            """, unsafe_allow_html=True)

            # Sparkline
            fig = go.Figure(go.Scatter(
                x=list(range(len(df))), y=df.iloc[:, 0].values,
                mode="lines", fill="tozeroy",
                line=dict(width=1.5, color=CYAN),
                fillcolor="rgba(0,212,255,0.06)",
            ))
            fig.update_layout(
                height=50, margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(visible=False), yaxis=dict(visible=False),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MACRO WIDGETS – Fed Countdown + NFP Surprise
# ═══════════════════════════════════════════════════════════════════════════════

def render_macro_widgets(macro):
    c1, c2 = st.columns(2)

    # Next FOMC estimate (approximate: every ~6 weeks)
    fomc_dates_2026 = [
        datetime(2026, 1, 29), datetime(2026, 3, 19), datetime(2026, 5, 7),
        datetime(2026, 6, 18), datetime(2026, 7, 30), datetime(2026, 9, 17),
        datetime(2026, 11, 5), datetime(2026, 12, 17),
    ]
    now = datetime.now()
    next_fomc = next((d for d in fomc_dates_2026 if d > now), fomc_dates_2026[-1])
    days_until = (next_fomc - now).days

    with c1:
        st.markdown(f"""
        <div class="nx-widget">
            <div class="nx-widget-label">Next Fed Decision</div>
            <div class="nx-widget-value" style="color:{ACCENT};">
                {next_fomc.strftime('%b %d')} <span style="color:{TEXT_DIM}; font-size:0.8rem;">({days_until}d)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # NFP surprise (latest - previous as % of previous)
    nfp = macro.get("nonfarm_payrolls")
    if nfp is not None and len(nfp) >= 2:
        nfp_lat = nfp.iloc[-1].values[0]
        nfp_prev = nfp.iloc[-2].values[0]
        nfp_surprise = ((nfp_lat - nfp_prev) / nfp_prev * 100) if nfp_prev != 0 else 0
        nfp_c = vc(nfp_surprise)
        with c2:
            st.markdown(f"""
            <div class="nx-widget">
                <div class="nx-widget-label">Last NFP Surprise</div>
                <div class="nx-widget-value" style="color:{nfp_c};">
                    {nfp_surprise:+.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SENTIMENT – News Feed with Impact Scores
# ═══════════════════════════════════════════════════════════════════════════════

def render_sentiment(news_df, agg_sent):
    sc = vc(agg_sent)
    sent_word = "Bullish" if agg_sent > 0.05 else ("Bearish" if agg_sent < -0.05 else "Neutral")
    badge_cls = "nx-badge-buy" if agg_sent > 0.05 else ("nx-badge-sell" if agg_sent < -0.05 else "nx-badge-neutral")

    c1, c2 = st.columns([1, 2])

    with c1:
        st.markdown(f"""
        <div class="nx-card" style="text-align:center; padding:24px 16px;">
            <div style="font-size:0.55rem; color:{TEXT_DIM}; letter-spacing:2.5px;
                        text-transform:uppercase; font-weight:600;">Aggregate Sentiment</div>
            <div style="font-family:{MONO}; font-size:3rem; font-weight:900; color:{sc};
                        line-height:1; margin:10px 0;">{agg_sent:+.3f}</div>
            <span class="nx-badge {badge_cls}">{sent_word}</span>
            <div style="height:4px; background:{BORDER}; border-radius:2px; margin-top:14px; overflow:hidden;">
                <div style="height:100%; width:{min(abs(agg_sent)*100,100):.0f}%; background:{sc};
                            border-radius:2px; float:{'left' if agg_sent>=0 else 'right'};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        if not news_df.empty and "sentiment_label" in news_df.columns:
            counts = news_df["sentiment_label"].value_counts()
            cmap = {"positive": BUY, "negative": SELL, "neutral": NEUTRAL}
            fig = go.Figure(go.Bar(
                x=counts.index, y=counts.values,
                marker_color=[cmap.get(l, NEUTRAL) for l in counts.index],
                text=counts.values, textposition="outside",
                textfont=dict(color=TEXT_SEC, size=11, family="JetBrains Mono"),
            ))
            fig.update_layout(**PL, height=200, showlegend=False, bargap=0.35,
                              yaxis_title="", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

    # News feed with impact badges
    if not news_df.empty and "sentiment_score" in news_df.columns:
        st.markdown(f'<div class="nx-section">News Sentiment Feed</div>', unsafe_allow_html=True)
        st.markdown('<div class="nx-card" style="max-height:360px; overflow-y:auto; padding:12px 18px;">',
                    unsafe_allow_html=True)
        for _, row in news_df.head(12).iterrows():
            score = row.get("sentiment_score", 0)
            label = row.get("sentiment_label", "neutral")
            impact = abs(score)

            if impact > 0.6:
                imp_label, imp_bg = "HIGH", "rgba(255,59,59,0.15)" if score < 0 else "rgba(0,255,65,0.15)"
                imp_color = SELL if score < 0 else BUY
            elif impact > 0.3:
                imp_label, imp_bg = "MED", "rgba(240,178,50,0.12)"
                imp_color = NEUTRAL
            else:
                imp_label, imp_bg = "LOW", "rgba(72,79,88,0.15)"
                imp_color = TEXT_DIM

            title = str(row.get("title", ""))[:90]
            source = str(row.get("source", ""))
            url = str(row.get("url", ""))

            if url:
                title_html = (f'<a href="{url}" target="_blank" rel="noopener noreferrer" '
                              f'class="nx-news-title" style="text-decoration:none; color:{TEXT};">{title}</a>')
            else:
                title_html = f'<div class="nx-news-title">{title}</div>'

            st.markdown(f"""
            <div class="nx-news-item">
                <div style="flex:1;">
                    {title_html}
                    <div class="nx-news-source">{source}</div>
                </div>
                <div class="nx-news-impact" style="background:{imp_bg}; color:{imp_color};">
                    {imp_label} {score:+.2f}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TRADE SETUPS – Auto-Generated Entry / Exit Points (GMT)
# ═══════════════════════════════════════════════════════════════════════════════

def _next_trading_day_gmt():
    """Return the next trading day (Mon–Fri) as a date, in GMT context."""
    from datetime import date
    today = datetime.utcnow().date()
    d = today if datetime.utcnow().hour < 14 else today + timedelta(days=1)
    while d.weekday() >= 5:  # skip Sat/Sun
        d += timedelta(days=1)
    return d


def _compute_trade_setups(price_df, vix_df, signal, stake: float = 193000.0):
    """
    Generate 3 trade setups based on current technicals:
      - Fibonacci retracement levels from 1-month swing range
      - Support / Resistance from recent pivots
      - ATR-14 for stop-loss sizing
      - Signal direction for bias
    Returns list of dicts.
    """
    last = price_df.iloc[-1]
    close = last["close"]

    # Swing range (full DataFrame, which is ~6 months)
    swing_high = price_df["high"].tail(22).max()
    swing_low = price_df["low"].tail(22).min()
    rng = swing_high - swing_low

    # Fibonacci levels
    fib = {
        "0.236": round(swing_high - rng * 0.236, 2),
        "0.382": round(swing_high - rng * 0.382, 2),
        "0.500": round(swing_high - rng * 0.500, 2),
        "0.618": round(swing_high - rng * 0.618, 2),
        "0.786": round(swing_high - rng * 0.786, 2),
    }

    # ATR-14
    h = price_df["high"].tail(15)
    l = price_df["low"].tail(15)
    c = price_df["close"].tail(15)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = round(tr.iloc[1:].mean(), 2)  # skip first NaN from shift

    # Key S/R levels
    recent_high = round(price_df["high"].tail(5).max(), 2)
    recent_low = round(price_df["low"].tail(5).min(), 2)
    prev_close = round(price_df.iloc[-2]["close"], 2)

    # EMA levels
    ema12 = round(last.get("ema_12", close), 2)
    ema26 = round(last.get("ema_26", close), 2)

    # VIX direction
    vix_rising = vix_df["close"].iloc[-1] > vix_df["close"].iloc[-3]

    setups = []

    if signal.direction.value == "SHORT" or (signal.direction.value == "NEUTRAL" and signal.strength < 0):
        # ── SHORT BIAS ───────────────────────────────────────────────────────

        # Setup 1: Fade rally to Fib resistance
        entry1 = fib["0.382"]
        sl1 = round(max(ema12, fib["0.236"]) + atr * 0.3, 2)
        tp1 = round(max(fib["0.786"], recent_low), 2)
        risk1 = round(sl1 - entry1, 2)
        reward1 = round(entry1 - tp1, 2)
        rr1 = round(reward1 / risk1, 1) if risk1 > 0 else 0

        setups.append({
            "label": "SHORT", "name": "Fib Rejection Fade",
            "thesis": f"Fade rally at Fib 0.382 (${entry1:.2f}) near EMA zone. "
                       f"MACD bearish, VIX {'rising' if vix_rising else 'elevated'}.",
            "entry": entry1, "stop": sl1, "target": tp1,
            "risk": risk1, "reward": reward1, "rr": rr1,
            "window": "14:30 – 15:30 GMT", "confidence": "HIGH" if signal.confluence_count >= 3 else "MED",
        })

        # Setup 2: Breakdown below recent low
        entry2 = round(recent_low - 0.50, 2)
        sl2 = round(fib["0.786"] + atr * 0.15, 2)
        tp2 = round(entry2 - atr * 1.2, 2)
        risk2 = round(sl2 - entry2, 2)
        reward2 = round(entry2 - tp2, 2)
        rr2 = round(reward2 / risk2, 1) if risk2 > 0 else 0

        setups.append({
            "label": "SHORT", "name": "Breakdown Momentum",
            "thesis": f"Break below ${recent_low:.2f} support triggers momentum sellers. "
                       f"Target measured move of 1.2x ATR.",
            "entry": entry2, "stop": sl2, "target": tp2,
            "risk": risk2, "reward": reward2, "rr": rr2,
            "window": "16:00 – 18:00 GMT", "confidence": "MED",
        })

        # Setup 3: Counter-trend LONG scalp at swing low
        entry3 = round(swing_low + atr * 0.1, 2)
        sl3 = round(swing_low - atr * 0.3, 2)
        tp3 = round(fib["0.786"], 2)
        risk3 = round(entry3 - sl3, 2)
        reward3 = round(tp3 - entry3, 2)
        rr3 = round(reward3 / risk3, 1) if risk3 > 0 else 0

        setups.append({
            "label": "LONG", "name": "Swing Low Scalp (Counter)",
            "thesis": f"Counter-trend bounce at monthly swing low ${swing_low:.2f}. "
                       f"Tight stop — scalp only.",
            "entry": entry3, "stop": sl3, "target": tp3,
            "risk": risk3, "reward": reward3, "rr": rr3,
            "window": "15:00 – 16:00 GMT", "confidence": "LOW",
        })

    else:
        # ── LONG / NEUTRAL BIAS ──────────────────────────────────────────────

        # Setup 1: Buy pullback to Fib support
        entry1 = fib["0.618"]
        sl1 = round(fib["0.786"] - atr * 0.15, 2)
        tp1 = round(min(fib["0.236"], recent_high), 2)
        risk1 = round(entry1 - sl1, 2)
        reward1 = round(tp1 - entry1, 2)
        rr1 = round(reward1 / risk1, 1) if risk1 > 0 else 0

        setups.append({
            "label": "LONG", "name": "Fib Support Bounce",
            "thesis": f"Buy pullback at Fib 0.618 (${entry1:.2f}). "
                       f"EMA support, VIX {'falling' if not vix_rising else 'stable'}.",
            "entry": entry1, "stop": sl1, "target": tp1,
            "risk": risk1, "reward": reward1, "rr": rr1,
            "window": "14:30 – 15:30 GMT", "confidence": "HIGH" if signal.confluence_count >= 3 else "MED",
        })

        # Setup 2: Breakout above recent high
        entry2 = round(recent_high + 0.50, 2)
        sl2 = round(fib["0.236"] - atr * 0.15, 2)
        tp2 = round(entry2 + atr * 1.2, 2)
        risk2 = round(entry2 - sl2, 2)
        reward2 = round(tp2 - entry2, 2)
        rr2 = round(reward2 / risk2, 1) if risk2 > 0 else 0

        setups.append({
            "label": "LONG", "name": "Breakout Momentum",
            "thesis": f"Break above ${recent_high:.2f} resistance with volume. "
                       f"Target 1.2x ATR measured move.",
            "entry": entry2, "stop": sl2, "target": tp2,
            "risk": risk2, "reward": reward2, "rr": rr2,
            "window": "16:00 – 18:00 GMT", "confidence": "MED",
        })

        # Setup 3: Counter-trend SHORT fade at swing high
        entry3 = round(swing_high - atr * 0.1, 2)
        sl3 = round(swing_high + atr * 0.3, 2)
        tp3 = round(fib["0.236"], 2)
        risk3 = round(sl3 - entry3, 2)
        reward3 = round(entry3 - tp3, 2)
        rr3 = round(reward3 / risk3, 1) if risk3 > 0 else 0

        setups.append({
            "label": "SHORT", "name": "Swing High Fade (Counter)",
            "thesis": f"Counter-trend fade at swing high ${swing_high:.2f}. "
                       f"Tight stop — scalp only.",
            "entry": entry3, "stop": sl3, "target": tp3,
            "risk": risk3, "reward": reward3, "rr": rr3,
            "window": "15:00 – 16:00 GMT", "confidence": "LOW",
        })

    # ── Enrich each setup with GMT dates, £1000 P&L, 3% drop scenario ────────
    trade_date = _next_trading_day_gmt()
    for s in setups:
        # Parse window string "HH:MM – HH:MM GMT" into entry/exit times
        parts = s["window"].replace(" GMT", "").split(" – ")
        s["entry_dt"] = f"{trade_date.strftime('%a %d %b')} {parts[0]} GMT"
        s["exit_dt"] = f"{trade_date.strftime('%a %d %b')} {parts[1]} GMT"

        # Hypothetical return on £1000
        if s["entry"] != 0:
            reward_pct = s["reward"] / s["entry"] * 100
            risk_pct = s["risk"] / s["entry"] * 100
        else:
            reward_pct = 0
            risk_pct = 0
        s["reward_pct"] = round(reward_pct, 2)
        s["profit_stake"] = round(stake * reward_pct / 100, 2)
        s["loss_stake"] = round(stake * risk_pct / 100, 2)

        # 3% market drop scenario
        s["drop_3pct"] = round(stake * 0.03, 2)

    return setups, {"swing_high": swing_high, "swing_low": swing_low, "atr": atr, "fib": fib}


def _build_setup_card_html(s, i, stake: float = 193000.0):
    """Build a single trade setup card as an HTML string."""
    stake_label = f"\u00a3{stake:,.0f}"
    is_long = s["label"] == "LONG"
    card_cls = "nx-card-buy" if is_long else "nx-card-sell"
    dc = BUY if is_long else SELL
    da = "▲" if is_long else "▼"
    cc = {"HIGH": BUY, "MED": NEUTRAL, "LOW": TEXT_DIM}
    cb = {"HIGH": "rgba(0,255,65,0.12)", "MED": "rgba(240,178,50,0.12)", "LOW": "rgba(72,79,88,0.15)"}
    tc = BUY if is_long else SELL
    slc = SELL if is_long else BUY
    rrc = BUY if s["rr"] >= 1.5 else (NEUTRAL if s["rr"] >= 1.0 else SELL)
    bar_w = min(s["reward"] / (s["risk"] + s["reward"] + 0.01) * 100, 100)

    return (
        f'<div class="{card_cls}" style="padding:16px 18px;">'
        # Header row: direction + confidence
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
        f'<div><span style="font-family:{MONO};font-size:1.1rem;font-weight:900;color:{dc};">{da} {s["label"]}</span>'
        f'<span style="font-size:0.55rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;margin-left:8px;">#{i+1}</span></div>'
        f'<span style="font-family:{MONO};font-size:0.6rem;font-weight:700;padding:2px 8px;border-radius:6px;background:{cb[s["confidence"]]};color:{cc[s["confidence"]]};">{s["confidence"]}</span>'
        f'</div>'
        # Name + thesis
        f'<div style="font-size:0.8rem;font-weight:700;color:{TEXT};margin-bottom:6px;">{s["name"]}</div>'
        f'<div style="font-size:0.7rem;color:{TEXT_SEC};line-height:1.4;margin-bottom:12px;">{s["thesis"]}</div>'
        # Entry/Target/Stop/R:R grid
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;">'
        f'<div><div style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;font-weight:600;">Entry</div>'
        f'<div style="font-family:{MONO};font-size:1rem;font-weight:800;color:{TEXT};">{s["entry"]:,.2f}</div></div>'
        f'<div><div style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;font-weight:600;">Target</div>'
        f'<div style="font-family:{MONO};font-size:1rem;font-weight:800;color:{tc};">{s["target"]:,.2f}</div></div>'
        f'<div><div style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;font-weight:600;">Stop Loss</div>'
        f'<div style="font-family:{MONO};font-size:1rem;font-weight:800;color:{slc};">{s["stop"]:,.2f}</div></div>'
        f'<div><div style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;font-weight:600;">R / R</div>'
        f'<div style="font-family:{MONO};font-size:1rem;font-weight:800;color:{rrc};">{s["rr"]:.1f} : 1</div></div>'
        f'</div>'
        # Risk/reward bar
        f'<div style="margin-top:10px;">'
        f'<div style="height:4px;background:{BORDER};border-radius:2px;overflow:hidden;display:flex;">'
        f'<div style="width:{bar_w:.0f}%;background:{dc};border-radius:2px;"></div></div>'
        f'<div style="display:flex;justify-content:space-between;margin-top:3px;">'
        f'<span style="font-family:{MONO};font-size:0.55rem;color:{slc};">-{s["risk"]:,.2f}</span>'
        f'<span style="font-family:{MONO};font-size:0.55rem;color:{tc};">+{s["reward"]:,.2f}</span>'
        f'</div></div>'
        # GMT date/time for entry and exit
        f'<div style="margin-top:10px;padding-top:8px;border-top:1px solid {BORDER};">'
        f'<div style="display:flex;justify-content:space-between;margin-bottom:4px;">'
        f'<div><span style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1px;text-transform:uppercase;">Entry</span>'
        f'<div style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">{s["entry_dt"]}</div></div>'
        f'<div style="text-align:right;"><span style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1px;text-transform:uppercase;">Exit</span>'
        f'<div style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">{s["exit_dt"]}</div></div>'
        f'</div></div>'
        # Hypothetical P&L
        f'<div style="margin-top:8px;padding-top:8px;border-top:1px solid {BORDER};">'
        f'<div style="font-size:0.5rem;color:{TEXT_DIM};letter-spacing:1.5px;text-transform:uppercase;font-weight:600;margin-bottom:6px;">Hypothetical on {stake_label}</div>'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<div style="text-align:center;flex:1;">'
        f'<div style="font-size:0.5rem;color:{TEXT_DIM};">Profit</div>'
        f'<div style="font-family:{MONO};font-size:0.9rem;font-weight:800;color:{BUY};">+\u00a3{s["profit_stake"]:,.2f}</div>'
        f'<div style="font-family:{MONO};font-size:0.55rem;color:{BUY};opacity:0.7;">+{s["reward_pct"]:.2f}%</div>'
        f'</div>'
        f'<div style="width:1px;height:30px;background:{BORDER};"></div>'
        f'<div style="text-align:center;flex:1;">'
        f'<div style="font-size:0.5rem;color:{TEXT_DIM};">Stop Loss</div>'
        f'<div style="font-family:{MONO};font-size:0.9rem;font-weight:800;color:{SELL};">-\u00a3{s["loss_stake"]:,.2f}</div>'
        f'</div>'
        f'<div style="width:1px;height:30px;background:{BORDER};"></div>'
        f'<div style="text-align:center;flex:1;">'
        f'<div style="font-size:0.5rem;color:{TEXT_DIM};">3% Drop</div>'
        f'<div style="font-family:{MONO};font-size:0.9rem;font-weight:800;color:{SELL};">-\u00a3{s["drop_3pct"]:,.2f}</div>'
        f'</div>'
        f'</div></div>'
        # Close card
        f'</div>'
    )


def render_trade_setups(price_df, vix_df, signal):
    # Investment amount input
    stake = st.number_input(
        "Investment Amount (\u00a3)",
        min_value=100.0,
        max_value=10_000_000.0,
        value=193_000.0,
        step=1000.0,
        format="%.0f",
        key="stake_input",
    )

    setups, meta = _compute_trade_setups(price_df, vix_df, signal, stake=stake)
    fib = meta["fib"]

    # Key levels bar
    levels_html = (
        f'<div class="nx-card" style="padding:12px 18px;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
        f'<div><span style="font-size:0.55rem;color:{TEXT_DIM};letter-spacing:2px;text-transform:uppercase;font-weight:600;">Key Levels</span></div>'
        f'<div style="display:flex;gap:12px;flex-wrap:wrap;">'
        f'<span style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">Swing H <span style="color:{TEXT};">{meta["swing_high"]:,.2f}</span></span>'
        f'<span style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">Swing L <span style="color:{TEXT};">{meta["swing_low"]:,.2f}</span></span>'
        f'<span style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">ATR-14 <span style="color:{NEUTRAL};">{meta["atr"]:,.2f}</span></span>'
        f'<span style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">Fib .382 <span style="color:{ACCENT};">{fib["0.382"]:,.2f}</span></span>'
        f'<span style="font-family:{MONO};font-size:0.65rem;color:{TEXT_SEC};">Fib .618 <span style="color:{ACCENT};">{fib["0.618"]:,.2f}</span></span>'
        f'</div></div></div>'
    )
    st.markdown(levels_html, unsafe_allow_html=True)

    # Trade setup cards
    cols = st.columns(3)
    for i, s in enumerate(setups):
        with cols[i]:
            st.markdown(_build_setup_card_html(s, i, stake=stake), unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTOR HEATMAP (Weighted by S&P 500 Index Impact)
# ═══════════════════════════════════════════════════════════════════════════════

def render_sectors(sector_df):
    if sector_df.empty:
        return

    # Add index weight and weighted impact
    sector_df = sector_df.copy()
    sector_df["weight"] = sector_df["symbol"].map(config.SECTOR_WEIGHTS).fillna(0)
    sector_df["weighted_impact"] = sector_df["change_pct"] * sector_df["weight"] / 100

    # Sort by absolute weighted impact (most impactful first)
    sector_df["abs_impact"] = sector_df["weighted_impact"].abs()
    sector_df.sort_values("abs_impact", ascending=False, inplace=True)
    sector_df.drop(columns=["abs_impact"], inplace=True)

    # Weighted index contribution summary bar
    total_impact = sector_df["weighted_impact"].sum()
    bull_impact = sector_df.loc[sector_df["weighted_impact"] > 0, "weighted_impact"].sum()
    bear_impact = sector_df.loc[sector_df["weighted_impact"] < 0, "weighted_impact"].sum()
    ic = vc(total_impact)
    st.markdown(f"""
    <div class="nx-card" style="padding:14px 20px;">
        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;">
            <div>
                <span style="font-size:0.55rem; color:{TEXT_DIM}; letter-spacing:2px;
                             text-transform:uppercase; font-weight:600;">Weighted Index Impact</span>
                <span style="font-family:{MONO}; font-size:1.3rem; font-weight:900; color:{ic};
                             margin-left:12px;">{total_impact:+.3f}%</span>
            </div>
            <div style="display:flex; gap:16px;">
                <span style="font-family:{MONO}; font-size:0.75rem; color:{BUY};">
                    Bull +{bull_impact:.3f}%</span>
                <span style="font-family:{MONO}; font-size:0.75rem; color:{SELL};">
                    Bear {bear_impact:.3f}%</span>
            </div>
            <div style="flex:1; min-width:200px; max-width:400px;">
                <div style="height:6px; background:{BORDER}; border-radius:3px; overflow:hidden;
                            display:flex;">
                    <div style="width:{max(bull_impact/(abs(bull_impact)+abs(bear_impact)+0.001)*100, 0):.0f}%;
                                background:{BUY}; border-radius:3px 0 0 3px;"></div>
                    <div style="width:{max(abs(bear_impact)/(abs(bull_impact)+abs(bear_impact)+0.001)*100, 0):.0f}%;
                                background:{SELL}; border-radius:0 3px 3px 0;"></div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sector tiles
    per_row = 4
    n_rows = (len(sector_df) + per_row - 1) // per_row
    for ri in range(n_rows):
        cols = st.columns(per_row)
        for ci in range(per_row):
            i = ri * per_row + ci
            if i >= len(sector_df):
                break
            r = sector_df.iloc[i]
            p = r["change_pct"]
            w = r["weight"]
            wi = r["weighted_impact"]
            intensity = min(abs(p) / 2.5, 1.0)
            if p >= 0:
                bg = f"rgba(0,255,65,{0.05 + intensity * 0.25})"
                bc = f"rgba(0,255,65,{0.1 + intensity * 0.2})"
                tc, arrow = BUY, "▲"
            else:
                bg = f"rgba(255,59,59,{0.05 + intensity * 0.25})"
                bc = f"rgba(255,59,59,{0.1 + intensity * 0.2})"
                tc, arrow = SELL, "▼"
            with cols[ci]:
                st.markdown(f"""
                <div class="nx-sector" style="background:{bg}; border-color:{bc};">
                    <div class="nx-sector-sym">{r['symbol']}
                        <span style="font-size:0.5rem; color:{TEXT_DIM}; margin-left:4px;">{w:.1f}%</span>
                    </div>
                    <div class="nx-sector-name">{r['sector']}</div>
                    <div class="nx-sector-pct" style="color:{tc};">{arrow} {p:+.2f}%</div>
                    <div style="font-family:{MONO}; font-size:0.65rem; color:{tc};
                                margin-top:2px; opacity:0.8;">Impact {wi:+.3f}%</div>
                    <div class="nx-sector-price">${r['price']:.2f}</div>
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    inject_theme()
    render_sidebar()
    render_header()

    # ── Data ──────────────────────────────────────────────────────────────────
    _demo_mode = False
    try:
        with st.spinner(""):
            ds = load_data()
    except Exception as e:
        st.warning(
            f"⚠ Live data unavailable: {e}  \n"
            "**Running in DEMO mode** with synthetic data."
        )
        ds = _generate_demo_data()
        _demo_mode = True

    price = ds["sp500_daily"].copy()
    vix = ds["vix_daily"].copy()
    macro = ds["macro"]
    news = ds["news"].copy()

    price = add_all_indicators(price)
    with st.spinner(""):
        news = score_headlines(news)
    agg_sent = aggregate_sentiment(news)
    signal = calculate_entry_point(price, vix, macro, news)

    # ── KPI Strip ─────────────────────────────────────────────────────────────
    render_kpi_strip(price, vix, signal)

    # ── Row 1: Signal Meter + Chart ───────────────────────────────────────────
    col_sig, col_chart = st.columns([2, 5])
    with col_sig:
        render_signal_meter(signal)
    with col_chart:
        st.markdown(f'<div class="nx-section">Price Action · S&amp;P 500 Daily</div>', unsafe_allow_html=True)
        render_chart(price.tail(100), vix, signal)

    # ── Row 1.5: Trade Setups ──────────────────────────────────────────────────
    st.markdown(f'<div class="nx-section">Trade Setups · Entry / Exit (GMT)</div>', unsafe_allow_html=True)
    render_trade_setups(price, vix, signal)

    # ── Row 2: Macro Cards + Widgets ──────────────────────────────────────────
    st.markdown(f'<div class="nx-section">Macro Environment</div>', unsafe_allow_html=True)
    render_macro(macro)
    render_macro_widgets(macro)

    # ── Row 3: Sentiment ──────────────────────────────────────────────────────
    st.markdown(f'<div class="nx-section">Market Sentiment · FinBERT NLP</div>', unsafe_allow_html=True)
    render_sentiment(news, agg_sent)

    # ── Row 4: Sectors ────────────────────────────────────────────────────────
    st.markdown(f'<div class="nx-section">Sector Performance</div>', unsafe_allow_html=True)
    if _demo_mode:
        st.caption("Sector data unavailable in demo mode.")
    else:
        try:
            render_sectors(load_sectors())
        except Exception as e:
            st.caption(f"Sector data loading … ({e})")

    # ── Footer ────────────────────────────────────────────────────────────────
    mode_tag = " · DEMO MODE" if _demo_mode else ""
    st.markdown(f"""
    <div class="nx-footer">
        NEXUS SP500 v2.0 · {price.index[-1].strftime('%Y-%m-%d')} ·
        S&amp;P 500 {price.iloc[-1]['close']:,.2f} ·
        Cache {config.CACHE_TTL_PRICE//60}min ·
        Cinematic Terminal by Nexus{mode_tag}
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
