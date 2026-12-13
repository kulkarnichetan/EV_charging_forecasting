from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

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

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "preprocessed_ev_data.csv"
MODEL_PATH = BASE_DIR / "forecasting_ev_model.pkl"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

app = FastAPI(title="EV Charging Demand & Adoption API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
model = joblib.load(MODEL_PATH)
_FORECAST_CACHE: dict[tuple, dict] = {}


def _run_county_forecast(county_df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = county_df.sort_values("Date").copy()
    county_code = float(ordered["county_encoded"].iloc[0])

    raw_hist = list(ordered["Electric Vehicle (EV) Total"].astype(float).values[-6:])
    while len(raw_hist) < 3:
        raw_hist.insert(0, raw_hist[0] if raw_hist else 0.0)

    historical_ev = raw_hist[-6:]
    cumulative_ev = list(np.cumsum(historical_ev))
    months_since_start = int(ordered["months_since_start"].max())
    latest_date = ordered["Date"].max()
    estimators = getattr(model, "estimators_", None)

    future_rows = []
    for i in range(1, horizon + 1):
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
            pred = max(0.0, float(model.predict(pd.DataFrame(row_values, columns=FEATURE_COLUMNS))[0]))
            pred_low = pred * 0.9
            pred_high = pred * 1.1

        future_rows.append(
            {
                "date": forecast_date.strftime("%Y-%m-%d"),
                "monthly_evs": int(round(pred)),
                "monthly_low": int(round(pred_low)),
                "monthly_high": int(round(pred_high)),
                "source": "Forecast",
                "bev": None,
                "phev": None,
                "ev_share_pct": None,
            }
        )

        historical_ev.append(pred)
        if len(historical_ev) > 6:
            historical_ev.pop(0)

        cumulative_ev.append(cumulative_ev[-1] + pred)
        if len(cumulative_ev) > 6:
            cumulative_ev.pop(0)

    hist_df = pd.DataFrame(
        {
            "date": ordered["Date"].dt.strftime("%Y-%m-%d"),
            "monthly_evs": ordered["Electric Vehicle (EV) Total"].round().astype(int),
            "monthly_low": ordered["Electric Vehicle (EV) Total"].round().astype(int),
            "monthly_high": ordered["Electric Vehicle (EV) Total"].round().astype(int),
            "source": "Historical",
            "bev": ordered["Battery Electric Vehicles (BEVs)"].round().astype(int),
            "phev": ordered["Plug-In Hybrid Electric Vehicles (PHEVs)"].round().astype(int),
            "ev_share_pct": ordered["Percent Electric Vehicles"].round(2),
        }
    )
    hist_df["cumulative_ev"] = hist_df["monthly_evs"].cumsum()
    hist_df["cumulative_low"] = hist_df["cumulative_ev"]
    hist_df["cumulative_high"] = hist_df["cumulative_ev"]

    last_cum = int(hist_df["cumulative_ev"].iloc[-1])
    fc_df = pd.DataFrame(future_rows)
    fc_df["cumulative_ev"] = fc_df["monthly_evs"].cumsum() + last_cum
    fc_df["cumulative_low"] = fc_df["monthly_low"].cumsum() + last_cum
    fc_df["cumulative_high"] = fc_df["monthly_high"].cumsum() + last_cum

    return hist_df, fc_df


def _enrich_charging(frame: pd.DataFrame, evs_per_charger: int, kwh_per_ev: float, dcfc_pct: int) -> pd.DataFrame:
    out = frame.copy()
    out["public_chargers"] = np.ceil(out["monthly_evs"] / max(1, evs_per_charger)).astype(int)
    out["dcfc_chargers"] = np.ceil(out["public_chargers"] * (dcfc_pct / 100.0)).astype(int)
    out["level2_chargers"] = np.maximum(0, out["public_chargers"] - out["dcfc_chargers"])
    out["daily_mwh"] = ((out["monthly_evs"] * kwh_per_ev) / 1000.0).round(2)
    out["peak_mw"] = (out["daily_mwh"] * 0.18).round(2)
    return out


def _filter_county_df(county: str, state: Optional[str]) -> pd.DataFrame:
    subset = df[df["County"] == county]
    if state and state != "All States":
        subset = subset[subset["State"] == state]
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"County '{county}' not found.")
    return subset.sort_values("Date")


@app.get("/api/meta")
def get_meta():
    latest = (
        df.sort_values("Date")
        .groupby(["County", "State"], as_index=False)
        .last()
        .sort_values("Electric Vehicle (EV) Total", ascending=False)
    )
    counties = [
        {
            "county": row["County"],
            "state": row["State"],
            "latest_evs": int(row["Electric Vehicle (EV) Total"]),
            "ev_share_pct": float(row["Percent Electric Vehicles"]),
        }
        for _, row in latest.iterrows()
    ]
    return {
        "states": sorted(df["State"].dropna().unique().tolist()),
        "counties": counties,
        "date_min": df["Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Date"].max().strftime("%Y-%m-%d"),
        "total_rows": int(len(df)),
    }


@app.get("/api/forecast")
def get_forecast(
    county: str,
    state: Optional[str] = None,
    horizon: int = Query(36, ge=6, le=60),
    evs_per_charger: int = Query(15, ge=5, le=40),
    kwh_per_ev_day: float = Query(10.5, ge=5.0, le=25.0),
    dcfc_share_pct: int = Query(20, ge=5, le=50),
):
    cty_df = _filter_county_df(county, state)
    cty_state = str(cty_df["State"].iloc[0])
    cache_key = (county, cty_state, horizon)
    if cache_key not in _FORECAST_CACHE:
        _FORECAST_CACHE[cache_key] = _run_county_forecast(cty_df, horizon)

    hist_base, fc_base = _FORECAST_CACHE[cache_key]
    hist = _enrich_charging(hist_base, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
    fc = _enrich_charging(fc_base, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)

    latest_monthly = int(hist["monthly_evs"].iloc[-1])
    prev_monthly = int(hist["monthly_evs"].iloc[-2]) if len(hist) > 1 else latest_monthly
    mom_pct = ((latest_monthly - prev_monthly) / prev_monthly * 100.0) if prev_monthly > 0 else 0.0

    hist_cum = int(hist["cumulative_ev"].iloc[-1])
    fc_cum = int(fc["cumulative_ev"].iloc[-1])
    cum_growth_pct = ((fc_cum - hist_cum) / hist_cum * 100.0) if hist_cum > 0 else 0.0

    latest_bev = int(hist["bev"].iloc[-1])
    bev_share_pct = (latest_bev / latest_monthly * 100.0) if latest_monthly > 0 else 0.0

    combined = pd.concat([hist, fc], ignore_index=True)
    # Cast to object before where() so float NaNs become Python None for JSON
    records = combined.astype(object).where(pd.notnull(combined), None).to_dict(orient="records")

    return {
        "county": county,
        "state": cty_state,
        "horizon": horizon,
        "kpis": {
            "latest_monthly_evs": latest_monthly,
            "mom_pct": round(mom_pct, 2),
            "bev_share_pct": round(bev_share_pct, 1),
            "current_cumulative_evs": hist_cum,
            "projected_cumulative_evs": fc_cum,
            "projected_monthly_evs": int(fc["monthly_evs"].iloc[-1]),
            "cum_growth_pct": round(cum_growth_pct, 2),
            "current_chargers": int(hist["public_chargers"].iloc[-1]),
            "projected_chargers": int(fc["public_chargers"].iloc[-1]),
            "new_chargers_needed": max(0, int(fc["public_chargers"].iloc[-1]) - int(hist["public_chargers"].iloc[-1])),
            "projected_dcfc": int(fc["dcfc_chargers"].iloc[-1]),
            "projected_level2": int(fc["level2_chargers"].iloc[-1]),
            "projected_daily_mwh": float(fc["daily_mwh"].iloc[-1]),
            "projected_peak_mw": float(fc["peak_mw"].iloc[-1]),
            "latest_date": str(hist["date"].iloc[-1]),
            "forecast_end_date": str(fc["date"].iloc[-1]),
        },
        "series": records,
    }


@app.get("/api/compare")
def get_compare(
    counties: str,
    state: Optional[str] = None,
    horizon: int = Query(36, ge=6, le=60),
    evs_per_charger: int = Query(15, ge=5, le=40),
    kwh_per_ev_day: float = Query(10.5, ge=5.0, le=25.0),
    dcfc_share_pct: int = Query(20, ge=5, le=50),
    normalize: bool = False,
):
    county_names = [c.strip() for c in counties.split(",") if c.strip()][:4]
    if not county_names:
        return {"series": [], "summaries": [], "keys": []}

    merged: dict[str, dict] = {}
    summaries = []
    keys = []

    for cty in county_names:
        cty_df = _filter_county_df(cty, state)
        cty_state = str(cty_df["State"].iloc[0])
        label = f"{cty}, {cty_state}"
        keys.append(label)

        cache_key = (cty, cty_state, horizon)
        if cache_key not in _FORECAST_CACHE:
            _FORECAST_CACHE[cache_key] = _run_county_forecast(cty_df, horizon)

        hist_base, fc_base = _FORECAST_CACHE[cache_key]
        hist = _enrich_charging(hist_base, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
        fc = _enrich_charging(fc_base, evs_per_charger, kwh_per_ev_day, dcfc_share_pct)
        all_df = pd.concat([hist, fc], ignore_index=True)

        base_cum = float(hist["cumulative_ev"].iloc[-1])
        end_cum = float(fc["cumulative_ev"].iloc[-1])
        growth_pct = ((end_cum - base_cum) / base_cum * 100.0) if base_cum > 0 else 0.0

        for _, row in all_df.iterrows():
            d = str(row["date"])
            if d not in merged:
                merged[d] = {"date": d}
            val = float(row["cumulative_ev"])
            if normalize and base_cum > 0:
                val = round((val - base_cum) / base_cum * 100.0, 2)
            merged[d][label] = val

        summaries.append(
            {
                "label": label,
                "current_monthly_evs": int(hist["monthly_evs"].iloc[-1]),
                "forecast_monthly_evs": int(fc["monthly_evs"].iloc[-1]),
                "cum_growth_pct": round(growth_pct, 2),
                "chargers_needed": int(fc["public_chargers"].iloc[-1]),
                "daily_mwh": float(fc["daily_mwh"].iloc[-1]),
            }
        )

    series = [merged[d] for d in sorted(merged.keys())]
    return {"series": series, "summaries": summaries, "keys": keys}


@app.get("/api/leaderboard")
def get_leaderboard(state: Optional[str] = None, limit: int = Query(15, ge=5, le=50)):
    subset = df if (not state or state == "All States") else df[df["State"] == state]
    latest = (
        subset.sort_values("Date")
        .groupby(["County", "State"], as_index=False)
        .last()
        .sort_values("Electric Vehicle (EV) Total", ascending=False)
        .head(limit)
    )
    return [
        {
            "label": f"{r['County']}, {r['State']}",
            "county": r["County"],
            "state": r["State"],
            "monthly_evs": int(r["Electric Vehicle (EV) Total"]),
            "bevs": int(r["Battery Electric Vehicles (BEVs)"]),
            "phevs": int(r["Plug-In Hybrid Electric Vehicles (PHEVs)"]),
            "ev_share_pct": float(r["Percent Electric Vehicles"]),
        }
        for _, r in latest.iterrows()
    ]


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
