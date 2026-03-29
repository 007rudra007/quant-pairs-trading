# Quantitative Pairs Trading System — Implementation Plan

Build a professional-grade pairs trading + volatility system for NIFTY/BankNifty, starting with the recommended entry point: **Phase 2, Task 4** (Engle-Granger cointegration on HDFC Bank & ICICI Bank), then building outward through all phases.

## Proposed Changes

### 1. Environment Setup

#### [NEW] `requirements.txt`
Install all required Python libraries:
- `pandas`, `numpy`, `scipy`, `matplotlib`, `statsmodels` — core math & data
- `yfinance` — 5 years of daily data for HDFC Bank (`HDFCBANK.NS`) and ICICI Bank (`ICICIBANK.NS`)
- `arch` — GARCH(1,1) volatility modeling (Task 5)
- `pykalman` — Kalman Filter dynamic hedge ratio (Task 6)
- `quantstats` — tearsheet generation (Task 12)

---

### 2. Phase 2: Alpha Research (Core Python Modules)

#### [NEW] `alpha/cointegration.py` (Task 4)
- Fetch 5 years of daily adjusted close data for HDFCBANK.NS and ICICIBANK.NS via `yfinance`
- Compute OLS hedge ratio (linear regression of one price on the other)
- Compute the spread: `spread = price_A - hedge_ratio * price_B`
- Run **Engle-Granger cointegration test** via `statsmodels.tsa.stattools.coint`
- Calculate Z-score of the spread
- Plot: price series, spread, Z-score with ±2σ bands
- Print test statistics (t-stat, p-value, critical values)

#### [NEW] `alpha/garch_model.py` (Task 5)
- Import spread from cointegration module
- Fit a **GARCH(1,1)** model on spread returns using `arch` library
- Compute rolling conditional volatility
- Generate volatility-adjusted Z-score thresholds (dynamic bands)
- Plot spread with GARCH volatility bands overlaid

#### [NEW] `alpha/kalman_filter.py` (Task 6)
- Implement **Kalman Filter** using `pykalman` to dynamically estimate hedge ratio
- Compare Kalman hedge ratio vs. static OLS hedge ratio over time
- Plot the evolving hedge ratio
- Compute Kalman-filtered spread and its Z-score

---

### 3. Phase 3: Event-Driven Backtester

#### [NEW] `backtester/engine.py` (Task 7)
- Event-driven architecture: `MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent`
- Process bars one-by-one, no look-ahead bias
- Portfolio class tracking positions, cash, equity curve

#### [NEW] `backtester/costs.py` (Task 8)
- Indian market friction model: STT, exchange transaction charges, SEBI turnover fees, stamp duty
- Applied automatically on each `FillEvent`

#### [NEW] `backtester/slippage.py` (Task 9)
- Randomized slippage model (0.5–1.5 ticks) applied to limit order fills
- Configurable latency simulation

---

### 4. Phase 4: Risk Management & Tearsheet

#### [NEW] `risk/metrics.py` (Tasks 10–11)
- `max_drawdown(equity_curve)` — peak-to-trough calculation
- `calmar_ratio(equity_curve)` — annualized return / max drawdown
- `historical_var(returns, confidence=0.99)` — 99% historical VaR

#### [NEW] `risk/tearsheet.py` (Task 12)
- Generate full PDF tearsheet using `quantstats`
- Metrics: Sharpe, Sortino, Kurtosis, monthly return heatmaps

---

### 5. Phase 1: Data Infrastructure (Later)

#### [NEW] `data/fetcher.py` (Task 1)
- Abstraction layer for data sources (yfinance initially, broker API later)

#### [NEW] `data/scrubber.py` (Task 3)
- Detect missing data packets, forward-fill gaps, align timestamps

> [!NOTE]
> Task 2 (TimescaleDB/ArcticDB setup) is deferred — we use flat files initially, then migrate to a proper time-series DB when moving to live trading.

---

### 6. Phase 6: Frontend UI (Bloomberg Terminal Aesthetic)

> [!IMPORTANT]
> Node.js is not currently installed. We will install it before building the UI.

#### [NEW] Next.js + TypeScript project in `ui/`
- 4-panel grid layout on true black (`#000000`) background
- Monospace font (Fira Code), amber (`#FFB000`) text, neon green/red directional colors
- **Top Left:** Spread Z-Score line chart with GARCH volatility bands (Lightweight Charts / Plotly)
- **Bottom Left:** Cointegration Matrix table (AG Grid) with live columns
- **Top Right:** Execution Log (scrolling terminal output)
- **Bottom Right:** Live Risk Report (Total Exposure, VaR, PnL, Margin)
- WebSocket integration for real-time data streaming

---

## Verification Plan

### Automated Tests
1. **Phase 2 verification** — Run `python alpha/cointegration.py` and verify:
   - Data downloaded successfully (5 years of daily OHLCV)
   - Engle-Granger p-value printed
   - Spread and Z-score plots saved to `output/` directory
   - No runtime errors

2. **GARCH verification** — Run `python alpha/garch_model.py`:
   - GARCH model converges without warnings
   - Volatility-adjusted bands plotted

3. **Kalman Filter verification** — Run `python alpha/kalman_filter.py`:
   - Dynamic hedge ratio plot generated
   - Kalman-filtered spread plotted

4. **Backtester verification** — Run `python backtester/engine.py`:
   - Event loop processes all bars
   - Equity curve generated with costs and slippage applied

5. **Risk verification** — Run `python risk/metrics.py`:
   - Max drawdown, Calmar ratio, VaR printed correctly

6. **UI verification** — Run `npm run dev` in `ui/` and verify 4-panel layout renders in browser

### Manual Verification
- Visually inspect all generated plots for correctness
- Verify Bloomberg Terminal aesthetic in browser (colors, fonts, grid layout)
