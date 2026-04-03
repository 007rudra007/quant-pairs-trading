# Quantitative Pairs Trading System

A professional-grade, event-driven pairs trading and statistical arbitrage system built for the Indian Equity Market (NSE: NIFTY/BankNifty). 

This project bridges a rigorous Python quantitative backend (Engineered with Cointegration, GARCH volatility modeling, and Kalman Filters) with a high-performance Next.js Bloomberg Terminal-style frontend.

![Bloomberg Terminal UI](ui/public/terminal_demo.png) *(Note: Add your screenshot to `ui/public`)*

## 📐 Architecture overview

The platform is strictly decoupled into a heavy quantitative backend and a thin React client:

1. **Python Quantitative Backend (`api/`, `alpha/`, `backtester/`, `risk/`)**
   * **Alpha Generation:** Fetches 5-year daily data via `yfinance`. Evaluates statistical mean-reversion via the **Engle-Granger cointegration test**.
   * **Dynamic Hedge Ratio:** Replaces static OLS betas with a **Kalman Filter** (`pykalman`), continually tracking unobserved states for the dynamic spread.
   * **Dynamic Volatility Bands:** Models conditional volatility of the spread via **GARCH(1,1)** using the `arch` library to dynamically widen entry/exit thresholds during market turbulence.
   * **Event-Driven Execution:** A rigid, bar-by-bar event loop that prevents look-ahead bias and simulates execution.
   * **Institutional Friction:** Applies exact Indian Market friction models (STT, SEBI fees, exchange fees, 18% GST on brokerage) and randomized slippage (latency jitter).
   * **API Layer:** Fast REST endpoints powered by **FastAPI** to expose pipeline runs and live Z-Scores.

2. **Next.js Frontend (`ui/`)**
   * **Framework:** React 18, Next.js (App Router), TypeScript.
   * **Aesthetic:** Classic Bloomberg Terminal design (black background, monospace fonts, pure RGB accents).
   * **Live Data Visualization:** Dynamic CSS Grid mapping the exact Python algorithmic outputs into 4 concurrent panels (Z-Score Meter, Execution Log, Cointegration Matrix, Risk Tearsheet).

## 🚀 Quick Start (Docker)

The fastest way to launch both the FastAPI backend and the Next.js frontend is via Docker Compose:

```bash
# Clone the repository
git clone https://github.com/yourusername/quant-pairs-system.git
cd quant-pairs-system

# Build and start the entire stack
docker-compose up --build
```
*   **Next.js UI:** Accessible at [http://localhost:3001](http://localhost:3001)
*   **FastAPI Backend:** Accessible at [http://localhost:8000](http://localhost:8000)
*   **API Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 💻 Local Development Setup

If you wish to modify the quant algorithms or frontend code, you can run the two services natively.

### 1. Python Backend
Prerequisites: Python 3.10+
```bash
# From the root directory, install dependencies
pip install -r requirements.txt

# Start the uvicorn development server
python api/server.py
```

### 2. Next.js Frontend
Prerequisites: Node.js 18+
```bash
# Move to the UI directory
cd ui

# Install node modules
npm install

# Start the Next.js development server
npm run dev
```

## 🧪 System Phases (Directory Structure)
The codebase reflects a progressive build from pure research to live integration:
*   `data/` (Phase 1/5): Abstracted data fetchers handling ticker alignments and ingestion.
*   `alpha/` (Phase 2): Mathematical modeling (`cointegration.py`, `kalman_filter.py`, `garch_model.py`).
*   `backtester/` (Phase 3): Institutional event-driven engine (`engine.py`, `costs.py`, `slippage.py`).
*   `risk/` (Phase 4): Tearsheet generators calculating Max Drawdown, Calmar Ratio, and 99% VaR.
*   `output/`: Directory holding local static artifacts (matplotlib charts, quantstats tearsheets) from ad-hoc script runs.
*   `api/`: Defines `server.py`, the bridge exposing the pipeline to the UI.
*   `ui/` (Phase 6): The React/Next.js frontend.

## 📄 License
This system is strictly for educational and backtesting purposes. Live trading involves extreme risk. 

Use at your own discretion.
