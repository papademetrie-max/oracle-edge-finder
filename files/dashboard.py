"""
dashboard.py — Oracle Edge Finder
===================================
Streamlit live dashboard.

Panels:
  1. Header + system status bar
  2. Bitcoin Forecast Panel  (price, MC chart, target probs, vol gauge)
  3. Weather Forecast Panel  (per-city cards with probability bars)
  4. Edge Finder Table       (sortable contract table with color-coded edges)
  5. Top Opportunities Panel (detailed cards for the 3 best contracts)
  6. Model Explainer Panel   (how the models work)

Auto-refreshes every 10 minutes via st.rerun() after countdown.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import time

# ── Page config (must be first Streamlit call)
st.set_page_config(
    page_title="Oracle Edge Finder",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* Dark terminal-style theme */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Header */
.oracle-header {
    background: linear-gradient(135deg, #0f1628 0%, #162040 50%, #0f1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.oracle-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}

.oracle-subtitle {
    color: #64748b;
    font-size: 0.875rem;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
}

/* Metric cards */
.metric-card {
    background: #0f1628;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    transition: border-color 0.2s;
}

.metric-card:hover { border-color: #38bdf8; }

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #38bdf8;
    line-height: 1.1;
}

.metric-label {
    font-size: 0.75rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

.metric-change-pos { color: #34d399; font-size: 0.85rem; }
.metric-change-neg { color: #f87171; font-size: 0.85rem; }

/* Section headers */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    padding: 8px 0;
    border-bottom: 1px solid #1e3a5f;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Edge badges */
.edge-strong   { background:#064e3b; color:#34d399; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.8rem; }
.edge-moderate { background:#1e3a5f; color:#60a5fa; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.8rem; }
.edge-weak     { background:#1f1f2e; color:#94a3b8; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.8rem; }

/* City weather card */
.city-card {
    background: #0f1628;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px;
    height: 100%;
}

.city-name {
    font-size: 1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 8px;
}

.city-temp {
    font-size: 2rem;
    font-weight: 700;
    color: #38bdf8;
    font-family: 'JetBrains Mono', monospace;
}

/* Opportunity card */
.opp-card {
    background: linear-gradient(135deg, #0f1f38 0%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-left: 4px solid #34d399;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 12px;
}

.opp-question {
    font-size: 1rem;
    font-weight: 500;
    color: #e2e8f0;
    margin-bottom: 12px;
    line-height: 1.4;
}

.opp-stats {
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
}

.opp-stat {
    text-align: center;
}

.opp-stat-val {
    font-size: 1.3rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
}

.opp-stat-label {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Status pill */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #064e3b;
    color: #34d399;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}

.pulse {
    width: 8px; height: 8px;
    background: #34d399;
    border-radius: 50%;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(52,211,153,0.4); }
    70%  { box-shadow: 0 0 0 8px rgba(52,211,153,0); }
    100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); }
}

/* Dataframe overrides */
.dataframe { font-family: 'JetBrains Mono', monospace !important; font-size: 0.8rem !important; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0a0e1a; border-right: 1px solid #1e3a5f; }

/* Tabs */
[data-testid="stTabs"] { background: transparent; }

div[data-testid="stTab"] > button {
    color: #64748b;
    font-weight: 500;
}

div[data-testid="stTab"] > button[aria-selected="true"] {
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg, #38bdf8, #818cf8); }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────
# SESSION STATE — initialise pipeline
# ──────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_scheduler():
    """Initialise and start the pipeline scheduler (runs once per session)."""
    from prediction_engine import PipelineScheduler
    scheduler = PipelineScheduler(interval_seconds=600)
    scheduler.start(run_immediately=True)
    return scheduler


def get_result():
    scheduler = get_scheduler()
    return scheduler.latest_result


# ──────────────────────────────────────────────────
# CHART HELPERS
# ──────────────────────────────────────────────────

CHART_BG   = "#0a0e1a"
GRID_COLOR = "#1e3a5f"
FONT_COLOR = "#94a3b8"
ACCENT     = "#38bdf8"
GREEN      = "#34d399"
RED        = "#f87171"
PURPLE     = "#818cf8"
ORANGE     = "#fb923c"

def _chart_layout(title: str = "", height: int = 350) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=FONT_COLOR, size=13), x=0.01),
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        font=dict(color=FONT_COLOR, family="JetBrains Mono"),
        height=height,
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis=dict(gridcolor=GRID_COLOR, zeroline=False, showgrid=True),
        yaxis=dict(gridcolor=GRID_COLOR, zeroline=False, showgrid=True),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )


def make_monte_carlo_chart(btc_forecast) -> go.Figure:
    """Render Monte Carlo fan chart with percentile bands."""
    pcts = btc_forecast.mc_percentiles
    days = list(range(len(pcts[50])))
    today = datetime.utcnow()
    dates = [today + __import__("datetime").timedelta(days=d) for d in days]

    fig = go.Figure()

    # 90% band
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1], hoverinfo="skip",
        y=list(pcts[95]) + list(reversed(pcts[5])),
        fill="toself", fillcolor="rgba(56,189,248,0.06)",
        line=dict(color="rgba(0,0,0,0)"), name="90% CI",
    ))
    # 50% band
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1], hoverinfo="skip",
        y=list(pcts[75]) + list(reversed(pcts[25])),
        fill="toself", fillcolor="rgba(56,189,248,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="50% CI",
    ))
    # Median
    fig.add_trace(go.Scatter(
        x=dates, y=pcts[50], name="Median",
        line=dict(color=ACCENT, width=2.5),
    ))
    # Current price line
    fig.add_hline(
        y=btc_forecast.current_price,
        line_dash="dot", line_color=ORANGE, line_width=1,
        annotation_text=f"Now: ${btc_forecast.current_price:,.0f}",
        annotation_font_color=ORANGE,
    )
    # Sample paths (50 paths for visual density)
    if len(btc_forecast.mc_paths) > 0:
        sample = btc_forecast.mc_paths[:40, :]
        for path in sample:
            fig.add_trace(go.Scatter(
                x=dates, y=path, mode="lines",
                line=dict(color="rgba(56,189,248,0.04)", width=1),
                hoverinfo="skip", showlegend=False,
            ))

    fig.update_layout(**_chart_layout("BTC Monte Carlo Simulation (60-day)", height=380))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return fig


def make_target_prob_chart(btc_forecast) -> go.Figure:
    """Horizontal bar chart of BTC target probabilities."""
    tp = btc_forecast.target_probs
    labels, values, colors = [], [], []
    for k, v in sorted(tp.items(), key=lambda x: x[1]):
        labels.append(k.replace("_", " ").replace("above", "↑").replace("below", "↓"))
        values.append(v)
        colors.append(GREEN if v > 50 else RED)

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=colors, text=[f"{v:.1f}%" for v in values],
        textposition="outside", textfont=dict(color=FONT_COLOR),
    ))
    fig.add_vline(x=50, line_dash="dash", line_color=FONT_COLOR, line_width=1)
    fig.update_layout(**_chart_layout("Model Probability per BTC Target", height=320))
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    return fig


def make_fear_greed_gauge(value: int, label: str) -> go.Figure:
    """Gauge chart for Fear & Greed Index."""
    color_map = {
        "Extreme Fear": RED, "Fear": "#fb923c", "Neutral": "#fbbf24",
        "Greed": "#a3e635", "Extreme Greed": GREEN,
    }
    color = color_map.get(label, ACCENT)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title=dict(text="Fear & Greed", font=dict(color=FONT_COLOR, size=13)),
        number=dict(font=dict(color=color, size=36, family="JetBrains Mono")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=FONT_COLOR, tickwidth=1,
                      tickvals=[0,25,50,75,100], ticktext=["X Fear","Fear","Neutral","Greed","X Greed"],
                      tickfont=dict(size=10, color=FONT_COLOR)),
            bar=dict(color=color, thickness=0.3),
            bgcolor=GRID_COLOR,
            borderwidth=0,
            steps=[
                dict(range=[0,25],  color="#1f1f2e"),
                dict(range=[25,45], color="#1f2430"),
                dict(range=[45,55], color="#1f2a1f"),
                dict(range=[55,75], color="#1a2e1a"),
                dict(range=[75,100],color="#132e13"),
            ],
        ),
    ))
    fig.update_layout(
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        height=200, margin=dict(l=20, r=20, t=30, b=10),
        font=dict(color=FONT_COLOR),
    )
    return fig


def make_weather_chart(city_forecast) -> go.Figure:
    """7-day temperature range + rain probability dual-axis chart."""
    fc = city_forecast.raw_forecast
    if not fc:
        return go.Figure()

    dates = [f["date"] for f in fc[:7]]
    t_max = [f.get("temp_max", 20) for f in fc[:7]]
    t_min = [f.get("temp_min", 10) for f in fc[:7]]
    rain  = [f.get("rain_prob", 30) for f in fc[:7]]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Temperature band
    fig.add_trace(go.Scatter(
        x=dates + dates[::-1],
        y=t_max + t_min[::-1],
        fill="toself", fillcolor="rgba(251,146,60,0.12)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name="Temp range",
    ))
    fig.add_trace(go.Scatter(x=dates, y=t_max, name="Max °C", line=dict(color=ORANGE, width=2)))
    fig.add_trace(go.Scatter(x=dates, y=t_min, name="Min °C", line=dict(color=ACCENT, width=2)))

    # Rain bars (secondary axis)
    fig.add_trace(go.Bar(
        x=dates, y=rain, name="Rain %",
        marker_color="rgba(56,189,248,0.25)",
        marker_line_color=ACCENT, marker_line_width=1,
    ), secondary_y=True)

    fig.update_layout(**_chart_layout(f"7-Day Forecast — {city_forecast.city}", height=280))
    fig.update_yaxes(title_text="°C", secondary_y=False, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Rain %", secondary_y=True, range=[0,110], gridcolor=GRID_COLOR)
    return fig


def make_edge_scatter(opps_df: pd.DataFrame) -> go.Figure:
    """Scatter: market_prob vs model_prob, colored by edge."""
    if opps_df is None or len(opps_df) == 0:
        return go.Figure()

    edge_abs = opps_df["Edge %"].abs()
    fig = go.Figure(go.Scatter(
        x=opps_df["Market %"], y=opps_df["Model %"],
        mode="markers+text",
        marker=dict(
            size=edge_abs.clip(6, 25),
            color=opps_df["Edge %"],
            colorscale=[[0,"#f87171"],[0.5,"#fbbf24"],[1,"#34d399"]],
            cmin=-30, cmax=30,
            colorbar=dict(title="Edge %", tickfont=dict(color=FONT_COLOR)),
            line=dict(width=1, color="rgba(255,255,255,0.2)"),
        ),
        text=opps_df["Source"],
        textposition="top center",
        textfont=dict(size=9, color=FONT_COLOR),
        hovertext=opps_df["Question"].str[:60],
        hoverinfo="text+x+y",
    ))
    # Fair value line
    fig.add_trace(go.Scatter(
        x=[0,100], y=[0,100], mode="lines",
        line=dict(color=FONT_COLOR, width=1, dash="dash"),
        showlegend=False, hoverinfo="skip", name="Fair value",
    ))
    fig.update_layout(**_chart_layout("Model Probability vs Market Probability", height=380))
    fig.update_xaxes(title_text="Market %", range=[0,105])
    fig.update_yaxes(title_text="Model %", range=[0,105])
    return fig


def make_vol_history_chart(ohlcv_dict) -> go.Figure:
    """Rolling volatility history from OHLCV data."""
    try:
        import pandas as pd
        df = pd.DataFrame(ohlcv_dict)
        df.index = pd.to_datetime(df.index)
        log_ret = np.log(df["close"] / df["close"].shift(1))
        vol30 = log_ret.rolling(30).std() * np.sqrt(365) * 100
        vol7  = log_ret.rolling(7).std()  * np.sqrt(365) * 100

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.index, y=vol30, name="30d Vol",
            line=dict(color=PURPLE, width=2), fill="tozeroy",
            fillcolor="rgba(129,140,248,0.06)",
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=vol7, name="7d Vol",
            line=dict(color=ORANGE, width=1.5, dash="dot"),
        ))
        fig.update_layout(**_chart_layout("Realised Volatility History", height=260))
        fig.update_yaxes(ticksuffix="%")
        return fig
    except Exception:
        return go.Figure()


# ──────────────────────────────────────────────────
# MAIN RENDER
# ──────────────────────────────────────────────────

def render_dashboard():
    result = get_result()

    # ── Header
    st.markdown(f"""
    <div class="oracle-header">
      <div>
        <div class="oracle-title">🔮 Oracle Edge Finder</div>
        <div class="oracle-subtitle">AI-POWERED PREDICTION MARKET SCANNER · LIVE</div>
      </div>
      <div style="text-align:right">
        <div class="status-live"><div class="pulse"></div>LIVE</div>
        <div style="color:#475569; font-size:0.75rem; margin-top:6px; font-family:'JetBrains Mono',monospace">
          Last update: {result.run_time[:19].replace("T"," ")} UTC
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Top KPI strip
    btc = result.btc_price
    fc  = result.btc_forecast
    n_opps = len(result.opportunities)
    top_edge = result.opportunities[0].edge if result.opportunities else 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    price_change = btc.get("change_24h_pct", 0)
    change_color = "metric-change-pos" if price_change >= 0 else "metric-change-neg"
    change_icon  = "▲" if price_change >= 0 else "▼"

    with k1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">${btc.get("price",0):,.0f}</div>
          <div class="{change_color}">{change_icon} {abs(price_change):.2f}%</div>
          <div class="metric-label">BTC / USD</div>
        </div>""", unsafe_allow_html=True)

    with k2:
        vol_pct = fc.vol_annual * 100 if fc else 0
        regime  = fc.vol_regime if fc else "—"
        reg_color = {"Low":"#34d399","Medium":"#fbbf24","High":"#fb923c","Extreme":"#f87171"}.get(regime, FONT_COLOR)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{vol_pct:.0f}%</div>
          <div style="color:{reg_color}; font-size:0.85rem;">{regime} vol</div>
          <div class="metric-label">Annual Volatility</div>
        </div>""", unsafe_allow_html=True)

    with k3:
        conf = fc.confidence if fc else 0
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{conf:.0f}%</div>
          <div class="metric-label">Model Confidence</div>
        </div>""", unsafe_allow_html=True)

    with k4:
        fg_val = result.fear_greed.get("value", 50)
        fg_lbl = result.fear_greed.get("label","—")
        fg_color = "#34d399" if fg_val>55 else ("#f87171" if fg_val<45 else "#fbbf24")
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:{fg_color};">{fg_val}</div>
          <div style="color:{fg_color}; font-size:0.8rem;">{fg_lbl}</div>
          <div class="metric-label">Fear & Greed</div>
        </div>""", unsafe_allow_html=True)

    with k5:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value">{n_opps}</div>
          <div class="metric-label">Edges Found</div>
        </div>""", unsafe_allow_html=True)

    with k6:
        edge_color = GREEN if top_edge > 0 else (RED if top_edge < 0 else FONT_COLOR)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="color:{edge_color};">{top_edge:+.1f}%</div>
          <div class="metric-label">Best Edge</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main tabs
    tab_btc, tab_wx, tab_edge, tab_top, tab_howto = st.tabs([
        "₿  Bitcoin Forecast",
        "🌤  Weather Models",
        "📊  Edge Finder",
        "⚡  Top Opportunities",
        "🧠  How It Works",
    ])

    # ════════════════════════════════════════
    # TAB 1: BTC FORECAST
    # ════════════════════════════════════════
    with tab_btc:
        if fc is None:
            st.warning("BTC forecast not yet available — pipeline running …")
            st.stop()

        col_mc, col_right = st.columns([3, 1])

        with col_mc:
            st.markdown('<div class="section-header">📈 Monte Carlo Simulation</div>', unsafe_allow_html=True)
            st.plotly_chart(make_monte_carlo_chart(fc), use_container_width=True, config={"displayModeBar": False})

        with col_right:
            st.markdown('<div class="section-header">📡 Model</div>', unsafe_allow_html=True)
            model_badge = "🟢 XGBoost" if "xgb" in fc.model_used else "🔵 GradBoost"
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:10px;">
              <div style="font-size:0.85rem;color:#94a3b8;">Model</div>
              <div style="color:#38bdf8;font-weight:600;">{model_badge}</div>
            </div>
            <div class="metric-card" style="margin-bottom:10px;">
              <div style="font-size:0.85rem;color:#94a3b8;">7-Day Median</div>
              <div class="metric-value" style="font-size:1.3rem;">${fc.forecast_7d:,.0f}</div>
            </div>
            <div class="metric-card" style="margin-bottom:10px;">
              <div style="font-size:0.85rem;color:#94a3b8;">30-Day Median</div>
              <div class="metric-value" style="font-size:1.3rem;">${fc.forecast_30d:,.0f}</div>
            </div>
            <div class="metric-card" style="margin-bottom:10px;">
              <div style="font-size:0.85rem;color:#94a3b8;">95% CI Range</div>
              <div style="color:#34d399;font-size:0.9rem;font-family:'JetBrains Mono',monospace;">
                ${fc.price_low_95:,.0f} – ${fc.price_high_95:,.0f}
              </div>
            </div>
            <div class="metric-card">
              <div style="font-size:0.85rem;color:#94a3b8;">68% CI Range</div>
              <div style="color:#fbbf24;font-size:0.9rem;font-family:'JetBrains Mono',monospace;">
                ${fc.price_low_68:,.0f} – ${fc.price_high_68:,.0f}
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.plotly_chart(make_fear_greed_gauge(fc.fear_greed, fc.fear_greed_label),
                            use_container_width=True, config={"displayModeBar": False})

        # Target probs + vol history
        col_tp, col_vh = st.columns([1,1])
        with col_tp:
            st.plotly_chart(make_target_prob_chart(fc), use_container_width=True, config={"displayModeBar": False})
        with col_vh:
            ohlcv_cached = None
            try:
                from prediction_engine import _cache
                import pandas as pd
                raw = _cache.get("btc_ohlcv", ttl_seconds=7200)
                if raw:
                    ohlcv_cached = raw
            except Exception:
                pass
            if ohlcv_cached:
                st.plotly_chart(make_vol_history_chart(ohlcv_cached), use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Volatility history unavailable — cache empty")

    # ════════════════════════════════════════
    # TAB 2: WEATHER
    # ════════════════════════════════════════
    with tab_wx:
        cfs = result.city_forecasts
        if not cfs:
            st.warning("Weather forecasts loading …")
            st.stop()

        st.markdown('<div class="section-header">🌍 City Forecasts</div>', unsafe_allow_html=True)

        city_list = list(cfs.keys())
        for row_start in range(0, len(city_list), 3):
            cols = st.columns(3)
            for i, col in enumerate(cols):
                idx = row_start + i
                if idx >= len(city_list):
                    break
                city = city_list[idx]
                cf = cfs[city]
                rain_color = "#34d399" if cf.rain_prob_today < 30 else ("#fb923c" if cf.rain_prob_today < 60 else "#f87171")
                with col:
                    st.markdown(f"""
                    <div class="city-card">
                      <div class="city-name">📍 {city}</div>
                      <div class="city-temp">{cf.current_temp:.1f}°C</div>
                      <div style="color:#64748b; font-size:0.8rem; margin-bottom:12px;">
                        Hi: {cf.temp_today_max:.1f}°  Lo: {cf.temp_today_min:.1f}°
                      </div>
                      <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.8rem;">
                        <div>🌧 Rain today<br><b style="color:{rain_color}">{cf.rain_prob_today:.0f}%</b></div>
                        <div>⛈ Storm today<br><b style="color:#f87171">{cf.storm_prob_today:.0f}%</b></div>
                        <div>📅 Rain this week<br><b style="color:#60a5fa">{cf.rain_prob_week:.0f}%</b></div>
                        <div>🌡 Above 30°C<br><b style="color:#fb923c">{cf.temp_above_30:.0f}%</b></div>
                        <div>🔥 Heatwave<br><b style="color:#fbbf24">{cf.heatwave_prob:.0f}%</b></div>
                        <div>❄ Freeze<br><b style="color:#93c5fd">{cf.freeze_prob:.0f}%</b></div>
                      </div>
                      <div style="margin-top:10px; font-size:0.7rem; color:#475569;">
                        Confidence: {cf.confidence:.0f}% · {cf.model_used}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">📈 7-Day Forecast Charts</div>', unsafe_allow_html=True)

        selected_city = st.selectbox("Select city for detailed chart", city_list)
        if selected_city in cfs:
            st.plotly_chart(make_weather_chart(cfs[selected_city]), use_container_width=True, config={"displayModeBar": False})

    # ════════════════════════════════════════
    # TAB 3: EDGE FINDER TABLE
    # ════════════════════════════════════════
    with tab_edge:
        st.markdown('<div class="section-header">🔍 All Detected Edges</div>', unsafe_allow_html=True)

        opps_df = result.opps_df
        if opps_df is None or len(opps_df) == 0:
            st.info("No edges exceed the minimum threshold yet. Data may still be loading.")
        else:
            # Filters
            fc1, fc2, fc3 = st.columns([1,1,2])
            with fc1:
                cat_filter = st.multiselect("Category", options=opps_df["Category"].unique().tolist(),
                                             default=opps_df["Category"].unique().tolist())
            with fc2:
                sig_filter = st.multiselect("Signal", options=["STRONG","MODERATE","WEAK"],
                                             default=["STRONG","MODERATE","WEAK"])
            with fc3:
                min_e = st.slider("Minimum |Edge %|", 0.0, 30.0, 3.0, 0.5)

            filtered = opps_df[
                opps_df["Category"].isin(cat_filter) &
                opps_df["Signal"].isin(sig_filter) &
                (opps_df["Edge %"].abs() >= min_e)
            ].copy()

            st.markdown(f"**{len(filtered)} contracts** matching filters")

            # Color-code the dataframe
            def color_edge(val):
                if val > 10:  return "background-color: #064e3b; color: #34d399;"
                elif val > 5: return "background-color: #1e3a5f; color: #60a5fa;"
                elif val < -10: return "background-color: #450a0a; color: #f87171;"
                elif val < -5: return "background-color: #2d1515; color: #fb923c;"
                return ""

            styled = filtered.style.applymap(color_edge, subset=["Edge %"]) \
                                    .format({"Market %":"{:.1f}","Model %":"{:.1f}","Edge %":"{:+.1f}",
                                             "Confidence":"{:.0f}","Kelly %":"{:.2f}","EV":"{:.4f}",
                                             "Volume 24h":"{:,.0f}"})
            st.dataframe(styled, use_container_width=True, height=420)

            # Scatter plot
            st.plotly_chart(make_edge_scatter(filtered), use_container_width=True, config={"displayModeBar": False})

    # ════════════════════════════════════════
    # TAB 4: TOP OPPORTUNITIES
    # ════════════════════════════════════════
    with tab_top:
        st.markdown('<div class="section-header">⚡ Top Opportunities Today</div>', unsafe_allow_html=True)

        opps = result.opportunities
        if not opps:
            st.info("No high-confidence edges found in current data. Check back after next refresh.")
        else:
            top3 = opps[:3]
            for i, opp in enumerate(top3, 1):
                edge_color = GREEN if opp.edge > 0 else RED
                border_color = "#34d399" if opp.signal_strength == "STRONG" else "#60a5fa"
                dir_label = "🟢 BUY YES" if opp.edge_direction == "BUY YES" else "🔴 BUY NO"

                st.markdown(f"""
                <div class="opp-card" style="border-left-color:{border_color}">
                  <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
                    <div style="color:#64748b; font-size:0.75rem; font-weight:600;">
                      #{i} · {opp.source} · {opp.category.upper()}
                    </div>
                    <div>
                      <span class="{'edge-strong' if opp.signal_strength=='STRONG' else ('edge-moderate' if opp.signal_strength=='MODERATE' else 'edge-weak')}">
                        {opp.signal_strength}
                      </span>
                    </div>
                  </div>
                  <div class="opp-question">{opp.question}</div>
                  <div class="opp-stats">
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:#64748b;">{opp.market_prob:.1f}%</div>
                      <div class="opp-stat-label">Market</div>
                    </div>
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:{ACCENT};">{opp.model_prob:.1f}%</div>
                      <div class="opp-stat-label">Model</div>
                    </div>
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:{edge_color};">{opp.edge:+.1f}%</div>
                      <div class="opp-stat-label">Edge</div>
                    </div>
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:#818cf8;">{opp.confidence:.0f}%</div>
                      <div class="opp-stat-label">Confidence</div>
                    </div>
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:#fbbf24;">{opp.kelly_fraction*100:.1f}%</div>
                      <div class="opp-stat-label">Kelly Size</div>
                    </div>
                    <div class="opp-stat">
                      <div class="opp-stat-val" style="color:#fb923c;">{opp.expected_value:+.4f}</div>
                      <div class="opp-stat-label">EV / $1</div>
                    </div>
                  </div>
                  <div style="margin-top:12px; padding-top:10px; border-top:1px solid #1e3a5f;
                              font-size:0.75rem; color:#64748b; display:flex; gap:16px; flex-wrap:wrap;">
                    <span>📡 Signal: <b style="color:{edge_color};">{dir_label}</b></span>
                    <span>💧 Vol 24h: <b>${opp.volume_24h:,.0f}</b></span>
                    <span>📅 Expires: <b>{opp.end_date[:10]}</b></span>
                    <span>🔬 {opp.notes[:80]}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # Remaining opportunities in a compact table
            if len(opps) > 3:
                st.markdown(f"<br>**+{len(opps)-3} more opportunities — see Edge Finder tab for full table**", unsafe_allow_html=True)

    # ════════════════════════════════════════
    # TAB 5: HOW IT WORKS
    # ════════════════════════════════════════
    with tab_howto:
        st.markdown("""
        <div class="section-header">🧠 System Architecture & Edge Detection Logic</div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            #### 🔮 How Edge Detection Works

            **Step 1: Market Price → Implied Probability**
            ```
            Contract price = $0.42
            Market probability = 42%
            ```

            **Step 2: Run Our Model**
            ```
            BTC target: $80k by year-end
            Lognormal model (vol=72%, drift=+8%):
            → Model probability = 57%
            ```

            **Step 3: Calculate Edge**
            ```
            Edge = Model Prob − Market Prob
                 = 57% − 42% = +15%

            A positive edge means the contract
            is UNDERPRICED by the market.
            → Signal: BUY YES
            ```

            **Step 4: Kelly Criterion Sizing**
            ```
            f* = (p × b − q) / b × (1/4)
            p = 0.57, b = 1.0 (binary)
            f* = (0.57 − 0.43) × 0.25 = 3.5%
            → Bet 3.5% of bankroll
            ```
            """)

        with col2:
            st.markdown("""
            #### 📊 BTC Forecasting Models

            **XGBoost Regression**
            - 40+ technical features (RSI, MACD, Bollinger, SMA ratios)
            - Predicts 7-day log return
            - Trained on rolling 120-day window

            **Monte Carlo Simulation (5,000 paths)**
            - Geometric Brownian Motion
            - Uses EWMA-estimated conditional volatility
            - 60-day simulation horizon
            - Produces full price distribution

            **Volatility Estimation**
            - EWMA (lambda=0.94, RiskMetrics-style)
            - 4 regimes: Low (<40%), Medium, High, Extreme (>90%)
            - Used to widen/narrow probability bands

            **Lognormal Target Probabilities**
            ```
            P(S_T ≥ K) = N(d₂)
            d₂ = [ln(S/K) + (μ−σ²/2)T] / (σ√T)
            ```
            """)

        st.markdown("""
        #### 🌤 Weather Model Pipeline

        | Step | Method | Detail |
        |------|--------|--------|
        | Data | Open-Meteo API | Free 7-day WMO forecast |
        | Temperature | Bayesian update | Prior = climatology, likelihood = forecast |
        | Rain | Beta-distribution calibration | Shrinks toward historical base rate |
        | Storm | WMO code + wind speed signal | Code ≥ 95 = thunderstorm boost |
        | Confidence | Source quality + consistency | 35–90% range |

        #### ⚡ Opportunity Ranking

        Contracts are ranked by: **|Edge| × (Confidence / 100)** — this rewards
        large edges from high-confidence models and penalises noisy signals.

        Only contracts with **edge > 3%** and **confidence > 40%** are shown.
        """)

    # ── Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ System Status")
        st.markdown(f"**Pipeline runs:** every 10 min")
        st.markdown(f"**Contracts scanned:** {len(result.contracts)}")
        st.markdown(f"**Data sources:**")
        st.markdown("- CoinGecko / Binance")
        st.markdown("- Open-Meteo")
        st.markdown("- Polymarket / Kalshi")
        st.markdown(f"\n**Model:** {result.btc_forecast.model_used if result.btc_forecast else 'N/A'}")

        freshness = result.data_freshness
        st.markdown("\n**Data freshness:**")
        for k, v in freshness.items():
            icon = "🟢" if v == "live" else "🟡"
            st.markdown(f"{icon} {k}: `{v}`")

        if result.errors:
            st.markdown("\n⚠️ **Errors:**")
            for e in result.errors:
                st.markdown(f"- {e}")

        if st.button("🔄 Force Refresh", use_container_width=True):
            with st.spinner("Running pipeline …"):
                from prediction_engine import run_full_pipeline
                new_result = run_full_pipeline(force_refresh=True)
                scheduler = get_scheduler()
                scheduler.latest_result = new_result
            st.success("Pipeline complete!")
            st.rerun()

    # ── Auto-refresh countdown
    st.markdown("---")
    refresh_cols = st.columns([4,1])
    with refresh_cols[0]:
        st.markdown(
            f"<div style='color:#475569; font-size:0.75rem; font-family:\"JetBrains Mono\",monospace;'>"
            f"⏱ Dashboard auto-refreshes every 10 minutes · "
            f"Run time: {result.run_time[:19].replace('T',' ')} UTC · "
            f"Contracts: {len(result.contracts)} · Edges: {len(result.opportunities)}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with refresh_cols[1]:
        if st.button("Refresh Now ↺"):
            st.rerun()


# ──────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    render_dashboard()
