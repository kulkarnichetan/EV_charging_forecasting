import base64
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Charging & Adoption Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLUMNS = [
    "months_since_start",
    "county_encoded",
    "ev_total_lag1",
    "ev_total_lag2",
    "ev_total_lag3",
    "ev_total_roll_mean_3",
    "ev_total_pct_change_1",
    "ev_total_pct_change_3",
    "ev_growth_slope",
]

CHART_COLORS = {
    "historical": "#38bdf8",
    "forecast": "#10b981",
    "band": "rgba(16, 185, 129, 0.16)",
    "bev": "#22d3ee",
    "phev": "#a78bfa",
    "pct": "#f59e0b",
    "grid": "rgba(148, 163, 184, 0.14)",
    "palette": ["#38bdf8", "#10b981", "#f59e0b", "#f472b6"],
}


# ---------------------------------------------------------------------------
# Styling & Theme
# ---------------------------------------------------------------------------
def apply_custom_styles(image_path: str) -> None:
    """Apply dark glassmorphic theme with optional local background image."""
    bg_css = "background: radial-gradient(circle at top right, #0f172a, #020617);"
    img_file = Path(image_path)
    if img_file.exists():
        encoded = base64.b64encode(img_file.read_bytes()).decode()
        bg_css = (
            f'background: linear-gradient(135deg, rgba(2, 6, 23, 0.90), rgba(15, 23, 42, 0.84)), '
            f'url("data:image/jpg;base64,{encoded}") no-repeat center center fixed;'
            f"background-size: cover;"
        )

    st.markdown(
        f"""
        <style>
            .stApp {{
                {bg_css}
                color: #f8fafc;
            }}
            section[data-testid="stSidebar"] {{
                background: rgba(15, 23, 42, 0.92);
                backdrop-filter: blur(12px);
                border-right: 1px solid rgba(148, 163, 184, 0.15);
            }}
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }}
            .hero-card {{
                background: linear-gradient(135deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.72));
                border: 1px solid rgba(56, 189, 248, 0.25);
                border-radius: 18px;
                padding: 1.6rem 2rem;
                margin-bottom: 1.25rem;
                box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
                backdrop-filter: blur(12px);
            }}
            .hero-badge {{
                display: inline-block;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #38bdf8;
                background: rgba(56, 189, 248, 0.12);
                border: 1px solid rgba(56, 189, 248, 0.3);
                padding: 0.25rem 0.75rem;
                border-radius: 999px;
                margin-bottom: 0.65rem;
            }}
            .hero-title {{
                font-size: 2.15rem;
                font-weight: 800;
                line-height: 1.2;
                margin: 0 0 0.4rem 0;
                background: linear-gradient(90deg, #f8fafc, #38bdf8, #34d399);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }}
            .hero-subtitle {{
                font-size: 1rem;
                color: #cbd5e1;
                margin: 0;
            }}
            .kpi-card {{
                background: rgba(15, 23, 42, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 14px;
                padding: 1.05rem 1.2rem;
                backdrop-filter: blur(10px);
                transition: border-color 0.2s ease, transform 0.2s ease;
            }}
            .kpi-card:hover {{
                border-color: rgba(56, 189, 248, 0.45);
                transform: translateY(-2px);
            }}
            .kpi-label {{
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #94a3b8;
                margin-bottom: 0.35rem;
                font-weight: 600;
            }}
            .kpi-value {{
                font-size: 1.75rem;
                font-weight: 700;
                color: #f8fafc;
                line-height: 1.15;
            }}
            .kpi-delta {{
                font-size: 0.82rem;
                margin-top: 0.35rem;
                font-weight: 500;
            }}
            .delta-pos {{ color: #34d399; }}
            .delta-neg {{ color: #f87171; }}
            .delta-neutral {{ color: #38bdf8; }}
            .insight-banner {{
                background: rgba(16, 185, 129, 0.10);
                border: 1px solid rgba(16, 185, 129, 0.30);
                border-radius: 12px;
                padding: 0.9rem 1.2rem;
                color: #e2e8f0;
                margin: 0.75rem 0 1rem 0;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                background: rgba(15, 23, 42, 0.65);
                padding: 0.4rem;
                border-radius: 12px;
                border: 1px solid rgba(148, 163, 184, 0.15);
            }}
            .stTabs [data-baseweb="tab"] {{
                border-radius: 8px;
                padding: 0.55rem 1.1rem;
                color: #cbd5e1;
                font-weight: 600;
            }}
            .stTabs [aria-selected="true"] {{
                background: rgba(56, 189, 248, 0.18) !important;
                color: #38bdf8 !important;
            }}
            .footer-note {{
                text-align: center;
                color: #94a3b8;
                font-size: 0.85rem;
                margin-top: 2rem;
                padding-top: 1rem;
                border-top: 1px solid rgba(148, 163, 184, 0.15);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("forecasting_ev_model.pkl")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("preprocessed_ev_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# Forecasting & Demand Logic
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def forecast_county(
    county_df: pd.DataFrame,
    _model,
    forecast_horizon: int = 36,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate iterative monthly EV adoption forecast with RandomForest uncertainty bands."""
    ordered = county_df.sort_values("Date").copy()
    county_code = ordered["county_encoded"].iloc[0]

    raw_hist = list(ordered["Electric Vehicle (EV) Total"].astype(float).values[-6:])
    # Pad short histories (< 3 months) so lag2/lag3 never raise IndexError
    while len(raw_hist) < 3:
        raw_hist.insert(0, raw_hist[0] if raw_hist else 0.0)

    historical_ev = raw_hist[-6:]
    cumulative_ev = list(np.cumsum(historical_ev))
    months_since_start = int(ordered["months_since_start"].max())
    latest_date = ordered["Date"].max()

    estimators = getattr(_model, "estimators_", None)
    future_rows = []

    for i in range(1, forecast_horizon + 1):
        forecast_date = latest_date + pd.DateOffset(months=i)
        months_since_start += 1

        lag1, lag2, lag3 = historical_ev[-1], historical_ev[-2], historical_ev[-3]
        roll_mean = float(np.mean([lag1, lag2, lag3]))
        pct_change_1 = (lag1 - lag2) / lag2 if lag2 != 0 else 0.0
        pct_change_3 = (lag1 - lag3) / lag3 if lag3 != 0 else 0.0
        recent_cum = cumulative_ev[-6:]
        ev_slope = (
            float(np.polyfit(range(len(recent_cum)), recent_cum, 1)[0])
            if len(recent_cum) >= 2
            else 0.0
        )

        row_values = np.array(
            [[
                months_since_start,
                county_code,
                lag1,
                lag2,
                lag3,
                roll_mean,
                pct_change_1,
                pct_change_3,
                ev_slope,
            ]],
            dtype=np.float32,
        )

        if estimators:
            tree_preds = np.array([tree.tree_.predict(row_values)[0, 0] for tree in estimators])
            pred = max(0.0, float(tree_preds.mean()))
            pred_low = max(0.0, float(np.percentile(tree_preds, 15)))
            pred_high = max(0.0, float(np.percentile(tree_preds, 85)))
        else:
            feature_df = pd.DataFrame(row_values, columns=FEATURE_COLUMNS)
            pred = max(0.0, float(_model.predict(feature_df)[0]))
            pred_low = pred * 0.9
            pred_high = pred * 1.1

        future_rows.append(
            {
                "Date": forecast_date,
                "Monthly EVs": round(pred),
                "Monthly Low": round(pred_low),
                "Monthly High": round(pred_high),
                "Source": "Forecast",
            }
        )

        historical_ev.append(pred)
        if len(historical_ev) > 6:
            historical_ev.pop(0)

        cumulative_ev.append(cumulative_ev[-1] + pred)
        if len(cumulative_ev) > 6:
            cumulative_ev.pop(0)

    hist_df = ordered[
        [
            "Date",
            "Electric Vehicle (EV) Total",
            "Battery Electric Vehicles (BEVs)",
            "Plug-In Hybrid Electric Vehicles (PHEVs)",
            "Percent Electric Vehicles",
        ]
    ].copy()
    hist_df = hist_df.rename(columns={"Electric Vehicle (EV) Total": "Monthly EVs"})
    hist_df["Monthly Low"] = hist_df["Monthly EVs"]
    hist_df["Monthly High"] = hist_df["Monthly EVs"]
    hist_df["Source"] = "Historical"
    hist_df["Cumulative EV"] = hist_df["Monthly EVs"].cumsum()
    hist_df["Cumulative Low"] = hist_df["Cumulative EV"]
    hist_df["Cumulative High"] = hist_df["Cumulative EV"]

    last_cum = float(hist_df["Cumulative EV"].iloc[-1])
    fc_df = pd.DataFrame(future_rows)
    fc_df["Cumulative EV"] = fc_df["Monthly EVs"].cumsum() + last_cum
    fc_df["Cumulative Low"] = fc_df["Monthly Low"].cumsum() + last_cum
    fc_df["Cumulative High"] = fc_df["Monthly High"].cumsum() + last_cum

    return hist_df, fc_df


def add_charging_metrics(
    df: pd.DataFrame,
    evs_per_charger: int,
    kwh_per_ev_day: float,
    dcfc_share_pct: int,
) -> pd.DataFrame:
    """Compute public charger requirements and grid energy demand from monthly EV fleet size."""
    out = df.copy()
    out["Public Chargers Needed"] = np.ceil(out["Monthly EVs"] / max(1, evs_per_charger)).astype(int)
    out["DC Fast Chargers"] = np.ceil(out["Public Chargers Needed"] * (dcfc_share_pct / 100.0)).astype(int)
    out["Level 2 Chargers"] = np.maximum(0, out["Public Chargers Needed"] - out["DC Fast Chargers"])
    out["Daily Demand (MWh)"] = (out["Monthly EVs"] * kwh_per_ev_day) / 1000.0
    # Approximate evening peak load assuming ~18% of daily energy is drawn in peak hour
    out["Est. Peak Load (MW)"] = out["Daily Demand (MWh)"] * 0.18
    return out


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def render_kpi_card(label: str, value: str, delta: str, delta_class: str = "delta-neutral") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta {delta_class}">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, title: str, yaxis_title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#f8fafc")),
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor=CHART_COLORS["grid"], showline=False),
        yaxis=dict(title=yaxis_title, gridcolor=CHART_COLORS["grid"], showline=False),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    apply_custom_styles("bg-ev.jpg")
    model = load_model()
    df = load_data()

    # --- Sidebar Controls ---
    with st.sidebar:
        st.markdown("## ⚙️ Forecast Controls")
        states = sorted(df["State"].dropna().unique().tolist())
        state_options = ["All States"] + states
        selected_state = st.selectbox("Filter by State", state_options, index=0)

        filtered_df = df if selected_state == "All States" else df[df["State"] == selected_state]
        county_list = sorted(filtered_df["County"].dropna().unique().tolist())

        top_county = (
            filtered_df.sort_values("Date")
            .groupby("County")["Electric Vehicle (EV) Total"]
            .last()
            .idxmax()
        )
        default_idx = county_list.index(top_county) if top_county in county_list else 0
        county = st.selectbox("Select County", county_list, index=default_idx)

        forecast_horizon = st.slider(
            "Forecast Horizon (Months)",
            min_value=6,
            max_value=60,
            value=36,
            step=6,
            help="Number of future months to project using the Random Forest model.",
        )

        st.markdown("---")
        st.markdown("## ⚡ Charging Planner")
        evs_per_charger = st.slider(
            "EVs per Public Charger",
            min_value=5,
            max_value=40,
            value=15,
            help="Target ratio of active EVs per public charging port (NREL benchmark ~12–20).",
        )
        kwh_per_ev_day = st.slider(
            "Avg Daily Energy / EV (kWh)",
            min_value=5.0,
            max_value=25.0,
            value=10.5,
            step=0.5,
        )
        dcfc_share_pct = st.slider(
            "DC Fast Charger Share (%)",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
        )

    # --- Validate Selected County ---
    county_df = filtered_df[filtered_df["County"] == county].sort_values("Date")
    if county_df.empty:
        st.warning(f"No data found for county '{county}'.")
        st.stop()

    county_state = county_df["State"].iloc[0]
    hist_df, fc_df = forecast_county(county_df, model, forecast_horizon=forecast_horizon)
    hist_df = add_charging_metrics(hist_df, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
    fc_df = add_charging_metrics(fc_df, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
    combined_df = pd.concat([hist_df, fc_df], ignore_index=True)

    # --- Hero Header ---
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">⚡ EV Charging Demand & Adoption Intelligence • {county}, {county_state}</div>
            <h1 class="hero-title">EV Adoption & Charging Demand Forecaster</h1>
            <p class="hero-subtitle">
                Interactive {forecast_horizon}-month ML forecast with uncertainty bands, infrastructure sizing,
                power grid load estimation, and multi-county benchmarking.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- KPI Row ---
    latest_monthly = float(hist_df["Monthly EVs"].iloc[-1])
    prev_monthly = float(hist_df["Monthly EVs"].iloc[-2]) if len(hist_df) > 1 else latest_monthly
    mom_pct = ((latest_monthly - prev_monthly) / prev_monthly * 100) if prev_monthly > 0 else 0.0

    hist_cum_total = float(hist_df["Cumulative EV"].iloc[-1])
    fc_cum_total = float(fc_df["Cumulative EV"].iloc[-1])
    cum_growth_pct = ((fc_cum_total - hist_cum_total) / hist_cum_total * 100) if hist_cum_total > 0 else 0.0

    latest_bev = float(hist_df["Battery Electric Vehicles (BEVs)"].iloc[-1])
    bev_share = (latest_bev / latest_monthly * 100) if latest_monthly > 0 else 0.0

    fc_end_chargers = int(fc_df["Public Chargers Needed"].iloc[-1])
    curr_chargers = int(hist_df["Public Chargers Needed"].iloc[-1])
    new_chargers_needed = max(0, fc_end_chargers - curr_chargers)
    fc_end_mwh = float(fc_df["Daily Demand (MWh)"].iloc[-1])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Latest Monthly EV Fleet",
            f"{int(latest_monthly):,}",
            f"{mom_pct:+.1f}% vs prior month • {bev_share:.0f}% BEV",
            "delta-pos" if mom_pct >= 0 else "delta-neg",
        )
    with k2:
        render_kpi_card(
            "Current Cumulative EV-Months",
            f"{int(hist_cum_total):,}",
            f"Through {hist_df['Date'].max().strftime('%b %Y')}",
            "delta-neutral",
        )
    with k3:
        render_kpi_card(
            f"Projected Cumulative ({forecast_horizon}m)",
            f"{int(fc_cum_total):,}",
            f"{cum_growth_pct:+.1f}% cumulative growth",
            "delta-pos" if cum_growth_pct >= 0 else "delta-neg",
        )
    with k4:
        render_kpi_card(
            f"Public Chargers Needed ({forecast_horizon}m)",
            f"{fc_end_chargers:,}",
            f"+{new_chargers_needed:,} new ports • {fc_end_mwh:.1f} MWh/day",
            "delta-neutral",
        )

    st.markdown(
        f"""
        <div class="insight-banner">
            <strong>Forecast Summary:</strong> Over the next <strong>{forecast_horizon} months</strong>,
            <strong>{county} ({county_state})</strong> is projected to reach
            <strong>{int(fc_df['Monthly EVs'].iloc[-1]):,}</strong> monthly active EVs
            (<strong>{cum_growth_pct:+.2f}%</strong> cumulative expansion), requiring an estimated
            <strong>{fc_end_chargers:,} public chargers</strong> ({int(fc_df['DC Fast Chargers'].iloc[-1]):,} DC Fast,
            {int(fc_df['Level 2 Chargers'].iloc[-1]):,} Level 2) and <strong>{fc_end_mwh:.2f} MWh/day</strong>
            in charging energy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Main Tabbed Workspace ---
    tab_forecast, tab_charging, tab_compare, tab_leaderboard = st.tabs(
        [
            "📈 Adoption Forecast",
            "⚡ Charging & Grid Demand",
            "🆚 Multi-County Compare",
            "🏆 Leaderboard & Export",
        ]
    )

    # ==================== TAB 1: ADOPTION FORECAST ====================
    with tab_forecast:
        metric_mode = st.radio(
            "Chart Metric View",
            ["Cumulative EV Trend", "Monthly Active EVs (with Confidence Band)"],
            horizontal=True,
        )

        fig = go.Figure()
        if metric_mode == "Cumulative EV Trend":
            fig.add_trace(
                go.Scatter(
                    x=hist_df["Date"],
                    y=hist_df["Cumulative EV"],
                    mode="lines+markers",
                    name="Historical",
                    line=dict(color=CHART_COLORS["historical"], width=3),
                    marker=dict(size=5),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Cumulative High"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Cumulative Low"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=CHART_COLORS["band"],
                    name="15th–85th Tree Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Cumulative EV"],
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(color=CHART_COLORS["forecast"], width=3, dash="dash"),
                    marker=dict(size=5),
                )
            )
            style_plotly_fig(fig, f"Cumulative EV Adoption — {county} ({county_state})", "Cumulative EV Count")
        else:
            fig.add_trace(
                go.Scatter(
                    x=hist_df["Date"],
                    y=hist_df["Monthly EVs"],
                    mode="lines+markers",
                    name="Historical Monthly EVs",
                    line=dict(color=CHART_COLORS["historical"], width=3),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Monthly High"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Monthly Low"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=CHART_COLORS["band"],
                    name="15th–85th Tree Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Monthly EVs"],
                    mode="lines+markers",
                    name="Forecast Monthly EVs",
                    line=dict(color=CHART_COLORS["forecast"], width=3, dash="dash"),
                )
            )
            style_plotly_fig(fig, f"Monthly Active EVs — {county} ({county_state})", "Monthly EV Count")

        st.plotly_chart(fig, use_container_width=True)

        # BEV vs PHEV + Electrification Share
        st.subheader("🔋 Fleet Composition: BEV vs. PHEV & Electrification Share")
        comp_fig = make_subplots(specs=[[{"secondary_y": True}]])
        comp_fig.add_trace(
            go.Bar(
                x=hist_df["Date"],
                y=hist_df["Battery Electric Vehicles (BEVs)"],
                name="BEVs",
                marker_color=CHART_COLORS["bev"],
            ),
            secondary_y=False,
        )
        comp_fig.add_trace(
            go.Bar(
                x=hist_df["Date"],
                y=hist_df["Plug-In Hybrid Electric Vehicles (PHEVs)"],
                name="PHEVs",
                marker_color=CHART_COLORS["phev"],
            ),
            secondary_y=False,
        )
        comp_fig.add_trace(
            go.Scatter(
                x=hist_df["Date"],
                y=hist_df["Percent Electric Vehicles"],
                name="% of Total Vehicles",
                mode="lines",
                line=dict(color=CHART_COLORS["pct"], width=2.5),
            ),
            secondary_y=True,
        )
        comp_fig.update_layout(
            barmode="stack",
            height=380,
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.55)",
            plot_bgcolor="rgba(15, 23, 42, 0.35)",
            hovermode="x unified",
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        comp_fig.update_yaxes(title_text="Vehicle Count", gridcolor=CHART_COLORS["grid"], secondary_y=False)
        comp_fig.update_yaxes(title_text="EV Share (%)", showgrid=False, secondary_y=True)
        st.plotly_chart(comp_fig, use_container_width=True)

    # ==================== TAB 2: CHARGING & GRID DEMAND ====================
    with tab_charging:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card(
                "Target DC Fast Chargers",
                f"{int(fc_df['DC Fast Chargers'].iloc[-1]):,}",
                f"{dcfc_share_pct}% of {fc_end_chargers:,} total ports",
            )
        with c2:
            render_kpi_card(
                "Target Level 2 Chargers",
                f"{int(fc_df['Level 2 Chargers'].iloc[-1]):,}",
                f"Ratio: 1 port per {evs_per_charger} EVs",
            )
        with c3:
            render_kpi_card(
                "Projected Peak Grid Load",
                f"{fc_df['Est. Peak Load (MW)'].iloc[-1]:.2f} MW",
                f"{fc_end_mwh:.1f} MWh/day @ {kwh_per_ev_day:.1f} kWh/EV",
            )

        st.write("")
        ch_col1, ch_col2 = st.columns(2)

        with ch_col1:
            charger_fig = go.Figure()
            charger_fig.add_trace(
                go.Scatter(
                    x=combined_df["Date"],
                    y=combined_df["Level 2 Chargers"],
                    stackgroup="one",
                    name="Level 2 Chargers",
                    line=dict(color="#38bdf8"),
                )
            )
            charger_fig.add_trace(
                go.Scatter(
                    x=combined_df["Date"],
                    y=combined_df["DC Fast Chargers"],
                    stackgroup="one",
                    name="DC Fast Chargers",
                    line=dict(color="#10b981"),
                )
            )
            style_plotly_fig(charger_fig, "Projected Public Charger Requirements", "Charging Ports", height=400)
            st.plotly_chart(charger_fig, use_container_width=True)

        with ch_col2:
            energy_fig = go.Figure()
            energy_fig.add_trace(
                go.Scatter(
                    x=hist_df["Date"],
                    y=hist_df["Daily Demand (MWh)"],
                    mode="lines",
                    name="Historical Daily Demand (MWh)",
                    line=dict(color="#38bdf8", width=2.5),
                )
            )
            energy_fig.add_trace(
                go.Scatter(
                    x=fc_df["Date"],
                    y=fc_df["Daily Demand (MWh)"],
                    mode="lines",
                    name="Forecast Daily Demand (MWh)",
                    line=dict(color="#f59e0b", width=3, dash="dash"),
                )
            )
            style_plotly_fig(energy_fig, "Estimated Daily Charging Energy Demand", "Energy (MWh / day)", height=400)
            st.plotly_chart(energy_fig, use_container_width=True)

    # ==================== TAB 3: MULTI-COUNTY COMPARISON ====================
    with tab_compare:
        top_compare_candidates = (
            filtered_df.sort_values("Date")
            .groupby("County")["Electric Vehicle (EV) Total"]
            .last()
            .sort_values(ascending=False)
            .index.tolist()
        )
        default_compare = [county]
        for candidate in top_compare_candidates:
            if candidate not in default_compare and len(default_compare) < 3:
                default_compare.append(candidate)

        multi_counties = st.multiselect(
            "Select up to 4 counties to compare",
            county_list,
            default=default_compare,
            max_selections=4,
        )
        normalize_growth = st.checkbox("Normalize to % Growth from Current Baseline", value=False)

        if multi_counties:
            comp_fig = go.Figure()
            summary_rows = []

            for idx, cty in enumerate(multi_counties):
                cty_raw = filtered_df[filtered_df["County"] == cty].sort_values("Date")
                c_hist, c_fc = forecast_county(cty_raw, model, forecast_horizon=forecast_horizon)
                c_hist = add_charging_metrics(c_hist, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
                c_fc = add_charging_metrics(c_fc, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
                c_all = pd.concat([c_hist, c_fc], ignore_index=True)

                base_cum = float(c_hist["Cumulative EV"].iloc[-1])
                end_cum = float(c_fc["Cumulative EV"].iloc[-1])
                growth_pct = ((end_cum - base_cum) / base_cum * 100) if base_cum > 0 else 0.0

                y_vals = (
                    ((c_all["Cumulative EV"] - base_cum) / base_cum * 100)
                    if (normalize_growth and base_cum > 0)
                    else c_all["Cumulative EV"]
                )

                color = CHART_COLORS["palette"][idx % len(CHART_COLORS["palette"])]
                comp_fig.add_trace(
                    go.Scatter(
                        x=c_all["Date"],
                        y=y_vals,
                        mode="lines",
                        name=f"{cty} ({cty_raw['State'].iloc[0]})",
                        line=dict(color=color, width=2.8),
                    )
                )

                summary_rows.append(
                    {
                        "County": f"{cty}, {cty_raw['State'].iloc[0]}",
                        "Current Monthly EVs": int(c_hist["Monthly EVs"].iloc[-1]),
                        f"Forecast Monthly EVs (+{forecast_horizon}m)": int(c_fc["Monthly EVs"].iloc[-1]),
                        "Cumulative Growth (%)": round(growth_pct, 2),
                        f"Chargers Needed (+{forecast_horizon}m)": int(c_fc["Public Chargers Needed"].iloc[-1]),
                        f"Daily Energy (+{forecast_horizon}m, MWh)": round(float(c_fc["Daily Demand (MWh)"].iloc[-1]), 2),
                    }
                )

            y_title = "Growth vs. Current Baseline (%)" if normalize_growth else "Cumulative EV Count"
            style_plotly_fig(comp_fig, f"Multi-County Trajectory ({forecast_horizon}-Month Horizon)", y_title, height=450)
            st.plotly_chart(comp_fig, use_container_width=True)

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Select at least one county above to compare adoption trajectories.")

    # ==================== TAB 4: LEADERBOARD & EXPORT ====================
    with tab_leaderboard:
        latest_per_county = (
            filtered_df.sort_values("Date")
            .groupby(["County", "State"], as_index=False)
            .last()
            .sort_values("Electric Vehicle (EV) Total", ascending=False)
            .head(15)
        )
        latest_per_county["Label"] = latest_per_county["County"] + ", " + latest_per_county["State"]

        lb_fig = go.Figure(
            go.Bar(
                x=latest_per_county["Electric Vehicle (EV) Total"][::-1],
                y=latest_per_county["Label"][::-1],
                orientation="h",
                marker=dict(
                    color=latest_per_county["Percent Electric Vehicles"][::-1],
                    colorscale="Tealgrn",
                    colorbar=dict(title="EV Share %"),
                ),
            )
        )
        style_plotly_fig(lb_fig, "Top 15 Counties by Latest Active EV Fleet", "County", height=460)
        lb_fig.update_layout(xaxis_title="Active EVs", yaxis_title="")
        st.plotly_chart(lb_fig, use_container_width=True)

        st.subheader(f"📥 Export Forecast Data — {county} ({county_state})")
        export_df = combined_df[
            [
                "Date",
                "Source",
                "Monthly EVs",
                "Cumulative EV",
                "Public Chargers Needed",
                "DC Fast Chargers",
                "Level 2 Chargers",
                "Daily Demand (MWh)",
                "Est. Peak Load (MW)",
            ]
        ].copy()
        export_df["Date"] = export_df["Date"].dt.strftime("%Y-%m-%d")

        st.download_button(
            label=f"Download {county}_{county_state}_ev_forecast.csv",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{county.lower().replace(' ', '_')}_{county_state.lower()}_ev_forecast.csv",
            mime="text/csv",
        )
        st.dataframe(export_df.tail(24), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="footer-note">Prepared for <strong>AICTE Internship Cycle 2 by S4F</strong> • '
        "Enhanced with Interactive Forecasting, Uncertainty Bands & Charging Demand Analytics</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
