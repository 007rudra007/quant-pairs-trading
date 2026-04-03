"""
API Server — FastAPI bridge between Next.js UI and the Python quant backend.

Start with:
  python api/server.py
  Runs on http://localhost:8000 | Docs at http://localhost:8000/docs
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Each module handles its own targeted warning suppression.

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ── Phase 2: Data pipeline router ─────────────────────────────────
from api.routes.data import router as data_router

# ── Phase 3: Risk engine router ─────────────────────────────────────
from api.routes.risk import router as risk_router

# ── Phase 4: AI Multi-Agent router ──────────────────────────────────
from api.routes.agent import router as agent_router

# ── Phase 5: Portfolio & Trading router ──────────────────────────────
from api.routes.portfolio import router as portfolio_router

# ── Quant modules ──────────────────────────────────────────────────
from alpha.cointegration import (
    fetch_data, compute_hedge_ratio, compute_spread,
    compute_zscore, run_cointegration_test,
)
from alpha.kalman_filter import run_kalman_filter
from alpha.garch_model import fit_garch
from backtester.engine import BacktestEngine
from risk.metrics import generate_risk_report

# ── App ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Aladdin Quant API",
    version="5.0.0",
    description="Quantitative trading platform: optimizer, backtester, risk engine, AI agents.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount routers ──────────────────────────────────────────────────
app.include_router(data_router)
app.include_router(risk_router)
app.include_router(agent_router)
app.include_router(portfolio_router)   # Phase 5


# ── Request model ──────────────────────────────────────────────────
class BacktestRequest(BaseModel):
    ticker_a: str = "HDFCBANK.NS"
    ticker_b: str = "ICICIBANK.NS"
    entry_z: float = Field(default=2.0, ge=0.5, le=5.0)
    exit_z: float = Field(default=0.0, ge=-1.0, le=2.0)
    stop_z: float = Field(default=4.0, ge=2.0, le=10.0)
    lookback_years: int = Field(default=5, ge=1, le=10)
    position_size: int = Field(default=100, ge=1)
    initial_capital: float = 1_000_000.0


# ── Pipeline ───────────────────────────────────────────────────────
def _run_pipeline(req: BacktestRequest) -> dict:
    print(f"\n[API] Pipeline: {req.ticker_a}/{req.ticker_b} "
          f"(entryZ={req.entry_z}, lookback={req.lookback_years}y)")

    # 1. Fetch data
    df = fetch_data(ticker_a=req.ticker_a, ticker_b=req.ticker_b,
                    years=req.lookback_years)
    n_bars = len(df)

    # 2. Cointegration test  (returns dict)
    coint = run_cointegration_test(df, ticker_a=req.ticker_a, ticker_b=req.ticker_b)

    # 3. OLS hedge ratio
    ols_alpha, ols_beta, ols_res = compute_hedge_ratio(df, req.ticker_a, req.ticker_b)
    ols_spread = compute_spread(df, ols_alpha, ols_beta, req.ticker_a, req.ticker_b)

    # 4. GARCH (fit on ols spread returns)
    garch_params = {}
    try:
        garch_res, cond_vol = fit_garch(ols_spread)
        garch_params = {
            "omega":       round(float(garch_res.params.get("omega", 0)), 6),
            "alpha1":      round(float(garch_res.params.get("alpha[1]", 0)), 6),
            "beta1":       round(float(garch_res.params.get("beta[1]", 0)), 6),
            "current_vol": round(float(cond_vol.iloc[-1]), 4),
            "mean_vol":    round(float(cond_vol.mean()), 4),
        }
    except Exception as e:
        print(f"[API] GARCH warn: {e}")

    # 5. Kalman filter  (returns kalman_alpha_series, kalman_beta_series, spread, beta_std)
    ka_s, kb_s, kalman_spread, beta_std = run_kalman_filter(
        df, ticker_a=req.ticker_a, ticker_b=req.ticker_b
    )
    zscore = compute_zscore(kalman_spread)
    current_z    = float(zscore.dropna().iloc[-1])
    current_beta = float(kb_s.iloc[-1])
    beta_range   = (round(float(kb_s.min()), 4), round(float(kb_s.max()), 4))

    # 6. Backtest
    engine = BacktestEngine(
        initial_capital=req.initial_capital,
        position_size=req.position_size,
        entry_z=req.entry_z,
        exit_z=req.exit_z,
        stop_z=req.stop_z,
        ticker_a=req.ticker_a,
        ticker_b=req.ticker_b
    )
    bt = engine.run(df, kalman_spread, zscore, kb_s)

    # 7. Risk report
    equity: pd.Series = bt["equity_curve"]
    risk = generate_risk_report(equity, initial_capital=req.initial_capital)

    # 8. Equity curve for charting (downsample ≤500 pts)
    eq_df = equity.reset_index()
    eq_df.columns = ["date", "equity"]
    step = max(1, len(eq_df) // 500)
    equity_chart = [
        {"date": str(r["date"])[:10], "equity": round(float(r["equity"]), 2)}
        for _, r in eq_df.iloc[::step].iterrows()
    ]

    # 9. Trade log (last 60)
    trade_rows = []
    tlog = bt.get("trade_log", pd.DataFrame())
    if isinstance(tlog, pd.DataFrame) and len(tlog):
        for _, row in tlog.tail(60).iterrows():
            trade_rows.append({
                "ts":     str(row.get("timestamp", ""))[:10],
                "ticker": str(row.get("ticker", "")),
                "side":   str(row.get("side", "")),
                "qty":    int(row.get("quantity", 0)),
                "price":  round(float(row.get("fill_price", 0)), 2),
                "comm":   round(float(row.get("commission", 0)), 2),
                "slip":   round(float(row.get("slippage", 0)), 4),
            })

    return {
        "status": "ok",
        "ticker_a": req.ticker_a,
        "ticker_b": req.ticker_b,
        "n_bars":   n_bars,
        "date_range": {
            "start": str(df.index[0])[:10],
            "end":   str(df.index[-1])[:10],
        },
        "cointegration": {
            "t_stat":      round(float(coint["t_stat"]), 4),
            "p_value":     round(float(coint["p_value"]), 6),
            "adf_pvalue":  round(float(coint["adf_pvalue"]), 6),
            "verdict":     coint["verdict"],
            "cointegrated": float(coint["p_value"]) < 0.05,
        },
        "hedge_ratio": {
            "ols_beta":    round(float(ols_beta), 6),
            "ols_r2":      round(float(ols_res.rsquared), 4),
            "kalman_beta": round(current_beta, 6),
            "beta_range":  beta_range,
            "beta_std":    round(float(beta_std.iloc[-1]) if not beta_std.empty else 0.0, 6),
        },
        "zscore": {
            "current":  round(current_z, 4),
            "signal":   ("SHORT_SPREAD" if current_z > req.entry_z else
                         "LONG_SPREAD"  if current_z < -req.entry_z else "FLAT"),
        },
        "garch": garch_params,
        "backtest": {
            "initial_capital":   req.initial_capital,
            "final_equity":      round(float(bt["final_equity"]), 2),
            "total_return_pct":  round(float(bt["total_return_pct"]), 4),
            "signals":           int(bt["signals_generated"]),
            "orders":            int(bt["orders_executed"]),
            "total_slippage":    round(float(bt["total_slippage"]), 2),
            "total_commissions": round(float(bt["total_commissions"]), 2),
            "total_friction":    round(float(bt["total_slippage"] + bt["total_commissions"]), 2),
        },
        "risk": {
            "total_return":    round(risk["total_return"], 4),
            "ann_return":      round(risk["annualized_return"], 4),
            "sharpe":          round(risk["sharpe_ratio"], 4),
            "sortino":         round(risk["sortino_ratio"], 4),
            "calmar":          round(risk["calmar_ratio"], 4),
            "max_drawdown":    round(risk["max_drawdown"], 4),
            "var_99":          round(risk["var_99"], 4),
            "cvar_99":         round(risk["expected_shortfall_99"], 4),
            "worst_day":       round(risk["worst_day"], 4),
            "best_day":        round(risk["best_day"], 4),
            "win_rate":        round(risk["win_rate"], 2),
            "kurtosis":        round(risk["kurtosis"], 4),
            "skewness":        round(risk["skewness"], 4),
            "winning_days":    int(risk["winning_days"]),
            "losing_days":     int(risk["losing_days"]),
        },
        "equity_curve": equity_chart,
        "trades": trade_rows,
    }


# ── Endpoints ──────────────────────────────────────────────────────
@app.post("/api/run-backtest")
async def run_backtest(req: BacktestRequest):
    try:
        return _run_pipeline(req)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/live-zscore")
async def live_zscore(
    ticker_a: str = "HDFCBANK.NS",
    ticker_b: str = "ICICIBANK.NS",
    lookback_years: int = 1,
):
    """Fast polling endpoint — just the latest Kalman Z-score."""
    try:
        df = fetch_data(ticker_a=ticker_a, ticker_b=ticker_b, years=lookback_years)
        ols_a, ols_b, _ = compute_hedge_ratio(df, ticker_a, ticker_b)
        _, kb_s, ks, _ = run_kalman_filter(df, ticker_a=ticker_a, ticker_b=ticker_b)
        z = compute_zscore(ks)
        return {
            "ticker_a":    ticker_a,
            "ticker_b":    ticker_b,
            "zscore":      round(float(z.dropna().iloc[-1]), 4),
            "kalman_beta": round(float(kb_s.iloc[-1]), 6),
            "timestamp":   datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health():
    from api.routes.data import _get_storage
    sc = _get_storage()
    storage_status = sc.health_check() if sc else {"status": "unavailable"}
    return {
        "status": "ok",
        "version": "2.0.0",
        "time": datetime.now(timezone.utc).isoformat(),
        "storage": storage_status,
    }


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  QUANT PAIRS API — http://localhost:8000")
    print("  Docs → http://localhost:8000/docs")
    print("=" * 50 + "\n")
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000)
