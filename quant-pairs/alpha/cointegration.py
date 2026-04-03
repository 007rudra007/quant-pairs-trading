"""
Task 4: Cointegration Analysis
===============================
Pull 5 years of daily data for HDFC Bank & ICICI Bank,
run Engle-Granger cointegration test, and plot the spread.

This is the foundation of the pairs trading strategy:
- Two stocks whose SPREAD reverts to a mean = cointegration
- We trade the spread, not the individual stocks
"""

import os
import sys
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
from datetime import datetime, timedelta
import yfinance as yf

# Force UTF-8 output on Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------
TICKER_A = "HDFCBANK.NS"
TICKER_B = "ICICIBANK.NS"
LOOKBACK_YEARS = 5
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------------------------------
# 1. Data Acquisition
# -----------------------------------------------------------------
def fetch_data(ticker_a: str = TICKER_A, ticker_b: str = TICKER_B,
               years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Fetch daily adjusted close prices for two tickers from Yahoo Finance.
    Returns a DataFrame with columns named after each ticker.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)

    print(f"[DATA] Fetching {years} years of daily data...")
    print(f"       {ticker_a}: {start_date.strftime('%Y-%m-%d')} -> {end_date.strftime('%Y-%m-%d')}")
    print(f"       {ticker_b}: {start_date.strftime('%Y-%m-%d')} -> {end_date.strftime('%Y-%m-%d')}")

    data_a = yf.download(ticker_a, start=start_date, end=end_date, auto_adjust=True, progress=False)
    data_b = yf.download(ticker_b, start=start_date, end=end_date, auto_adjust=True, progress=False)

    if data_a.empty or data_b.empty:
        raise ValueError("Failed to download data. Check ticker symbols and internet connection.")

    # Align on common trading dates
    df = pd.DataFrame({
        ticker_a: data_a['Close'].squeeze(),
        ticker_b: data_b['Close'].squeeze()
    }).dropna()

    print(f"[DATA] Downloaded {len(df)} aligned trading days")
    print(f"       {ticker_a}: Rs.{df[ticker_a].iloc[0]:.2f} -> Rs.{df[ticker_a].iloc[-1]:.2f}")
    print(f"       {ticker_b}: Rs.{df[ticker_b].iloc[0]:.2f} -> Rs.{df[ticker_b].iloc[-1]:.2f}")

    return df


# -----------------------------------------------------------------
# 2. OLS Hedge Ratio
# -----------------------------------------------------------------
def compute_hedge_ratio(df: pd.DataFrame, ticker_a: str = TICKER_A,
                        ticker_b: str = TICKER_B) -> tuple:
    """
    Compute the static hedge ratio via OLS regression:
        price_A = alpha + beta * price_B + epsilon
    
    Returns (alpha, beta, ols_result)
    The spread is: price_A - beta * price_B - alpha
    """
    y = df[ticker_a].values
    x = sm.add_constant(df[ticker_b].values)

    ols_result = sm.OLS(y, x).fit()
    alpha = ols_result.params[0]
    beta = ols_result.params[1]

    print(f"\n[OLS] Hedge Ratio (beta): {beta:.6f}")
    print(f"      Intercept (alpha):   {alpha:.6f}")
    print(f"      R²:              {ols_result.rsquared:.4f}")
    print(f"      Interpretation:  1 unit {ticker_a} hedged with {beta:.4f} units {ticker_b}")

    return alpha, beta, ols_result


# -----------------------------------------------------------------
# 3. Spread & Z-Score Calculation
# -----------------------------------------------------------------
def compute_spread(df: pd.DataFrame, alpha: float, beta: float,
                   ticker_a: str = TICKER_A, ticker_b: str = TICKER_B) -> pd.Series:
    """
    Compute the spread: spread = price_A - beta * price_B - alpha
    This is the OLS residual / cointegration residual.
    """
    spread = df[ticker_a] - beta * df[ticker_b] - alpha
    spread.name = "Spread"
    return spread


def compute_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """
    Compute rolling Z-score of the spread.
    Z = (spread - rolling_mean) / rolling_std
    
    A rolling window is used to adapt to regime changes.
    """
    rolling_mean = spread.rolling(window=window).mean()
    rolling_std = spread.rolling(window=window).std()
    zscore = (spread - rolling_mean) / rolling_std
    zscore.name = "Z-Score"
    return zscore


def compute_half_life(spread: pd.Series) -> float:
    """
    Estimate the half-life of mean reversion using the Ornstein-Uhlenbeck model.
    
    We regress: delta_spread(t) = theta * spread(t-1) + epsilon
    Half-life = -ln(2) / theta
    """
    spread_lag = spread.shift(1)
    spread_diff = spread - spread_lag
    spread_lag = spread_lag.iloc[1:]
    spread_diff = spread_diff.iloc[1:]

    x = sm.add_constant(spread_lag.values)
    y = spread_diff.values
    result = sm.OLS(y, x).fit()
    theta = result.params[1]

    if theta >= 0:
        half_life = float('inf')
        print(f"\n[HALF-LIFE] theta = {theta:.6f} (non-mean-reverting!)")
    else:
        half_life = -np.log(2) / theta
        print(f"\n[HALF-LIFE] theta = {theta:.6f}")
        print(f"            Half-life: {half_life:.1f} trading days (~{half_life/252*12:.1f} months)")

    return half_life


# -----------------------------------------------------------------
# 4. Engle-Granger Cointegration Test
# -----------------------------------------------------------------
def run_cointegration_test(df: pd.DataFrame, ticker_a: str = TICKER_A,
                           ticker_b: str = TICKER_B) -> dict:
    """
    Run the Engle-Granger two-step cointegration test.
    
    Step 1: OLS regression of price_A on price_B
    Step 2: ADF test on the residuals (the spread)
    
    Also uses statsmodels.coint() for the combined test.
    """
    print("\n" + "=" * 60)
    print("  ENGLE-GRANGER COINTEGRATION TEST")
    print("=" * 60)

    # Using statsmodels coint() function
    t_stat, p_value, crit_values = coint(df[ticker_a], df[ticker_b])

    print(f"\n  Test Statistic:  {t_stat:.4f}")
    print(f"  P-Value:         {p_value:.6f}")
    print(f"  Critical Values:")
    print(f"    1%:  {crit_values[0]:.4f}")
    print(f"    5%:  {crit_values[1]:.4f}")
    print(f"    10%: {crit_values[2]:.4f}")

    # Interpret
    if p_value < 0.01:
        verdict = "STRONG cointegration (p < 0.01) [YES]"
    elif p_value < 0.05:
        verdict = "SIGNIFICANT cointegration (p < 0.05) [YES]"
    elif p_value < 0.10:
        verdict = "WEAK cointegration (p < 0.10) [MAYBE]"
    else:
        verdict = "NO cointegration detected [NO]"

    print(f"\n  ==> VERDICT: {verdict}")

    # Also run ADF on residuals for completeness
    alpha, beta, _ = compute_hedge_ratio(df, ticker_a, ticker_b)
    spread = compute_spread(df, alpha, beta, ticker_a, ticker_b)
    adf_stat, adf_pvalue, _, _, adf_crit, _ = adfuller(spread.dropna())

    print(f"\n  ADF Test on Spread Residuals:")
    print(f"    ADF Statistic: {adf_stat:.4f}")
    print(f"    P-Value:       {adf_pvalue:.6f}")
    print(f"    1%: {adf_crit['1%']:.4f}  5%: {adf_crit['5%']:.4f}  10%: {adf_crit['10%']:.4f}")

    return {
        "t_stat": t_stat,
        "p_value": p_value,
        "critical_values": crit_values,
        "adf_stat": adf_stat,
        "adf_pvalue": adf_pvalue,
        "alpha": alpha,
        "beta": beta,
        "spread": spread,
        "verdict": verdict
    }


# -----------------------------------------------------------------
# 5. Visualization (Bloomberg Terminal Aesthetic)
# -----------------------------------------------------------------
def setup_bloomberg_style():
    """Configure matplotlib to match Bloomberg Terminal aesthetic."""
    plt.rcParams.update({
        'figure.facecolor': '#0C0C0C',
        'axes.facecolor': '#0C0C0C',
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#FFB000',
        'text.color': '#FFB000',
        'xtick.color': '#888888',
        'ytick.color': '#888888',
        'grid.color': '#1A1A1A',
        'grid.alpha': 0.8,
        'font.family': 'monospace',
        'font.size': 10,
        'figure.dpi': 150,
    })


def plot_price_series(df: pd.DataFrame, ticker_a: str = TICKER_A,
                      ticker_b: str = TICKER_B):
    """Plot the two price series on a dual-axis chart."""
    setup_bloomberg_style()
    fig, ax1 = plt.subplots(figsize=(14, 5))

    color_a = '#00FF00'  # Neon green
    color_b = '#FF6600'  # Orange

    ax1.plot(df.index, df[ticker_a], color=color_a, linewidth=0.8,
             label=ticker_a, alpha=0.9)
    ax1.set_ylabel(f'{ticker_a} (INR)', color=color_a, fontsize=11)
    ax1.tick_params(axis='y', labelcolor=color_a)

    ax2 = ax1.twinx()
    ax2.plot(df.index, df[ticker_b], color=color_b, linewidth=0.8,
             label=ticker_b, alpha=0.9)
    ax2.set_ylabel(f'{ticker_b} (INR)', color=color_b, fontsize=11)
    ax2.tick_params(axis='y', labelcolor=color_b)

    ax1.set_title('PRICE SERIES | HDFC BANK vs ICICI BANK', fontsize=13,
                  color='#FFB000', fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left',
               facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000')

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "01_price_series.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"\n[PLOT] Saved: {filepath}")


def plot_spread(spread: pd.Series, ticker_a: str = TICKER_A,
                ticker_b: str = TICKER_B):
    """Plot the raw spread with mean and ±2σ bands."""
    setup_bloomberg_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    mean = spread.mean()
    std = spread.std()

    ax.plot(spread.index, spread, color='#00BFFF', linewidth=0.8, alpha=0.9)
    ax.axhline(mean, color='#FFB000', linewidth=1, linestyle='--', label=f'Mean: {mean:.2f}')
    ax.axhline(mean + 2 * std, color='#FF0000', linewidth=0.8, linestyle='--',
               label=f'+2s: {mean + 2*std:.2f}', alpha=0.7)
    ax.axhline(mean - 2 * std, color='#00FF00', linewidth=0.8, linestyle='--',
               label=f'-2s: {mean - 2*std:.2f}', alpha=0.7)

    ax.fill_between(spread.index, mean + 2 * std, mean - 2 * std,
                    color='#FFB000', alpha=0.05)

    ax.set_title('SPREAD | OLS RESIDUAL (HDFC - beta*ICICI - alpha)', fontsize=13,
                 color='#FFB000', fontweight='bold', pad=15)
    ax.set_ylabel('Spread Value (INR)', fontsize=11)
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000',
              fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "02_spread.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


def plot_zscore(zscore: pd.Series):
    """Plot the Z-score with trading signal bands."""
    setup_bloomberg_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(zscore.index, zscore, color='#00BFFF', linewidth=0.8, alpha=0.9)

    # Trading signal zones
    ax.axhline(0, color='#FFB000', linewidth=0.8, linestyle='-', alpha=0.5)
    ax.axhline(2.0, color='#FF0000', linewidth=1.2, linestyle='--', label='SHORT signal (+2s)')
    ax.axhline(-2.0, color='#00FF00', linewidth=1.2, linestyle='--', label='LONG signal (-2s)')
    ax.axhline(1.0, color='#FF6600', linewidth=0.6, linestyle=':', alpha=0.5)
    ax.axhline(-1.0, color='#66FF00', linewidth=0.6, linestyle=':', alpha=0.5)

    # Color the extreme zones
    ax.fill_between(zscore.index, 2.0, zscore.clip(lower=2.0),
                    color='#FF0000', alpha=0.15, label='Short zone')
    ax.fill_between(zscore.index, -2.0, zscore.clip(upper=-2.0),
                    color='#00FF00', alpha=0.15, label='Long zone')

    ax.set_title('Z-SCORE | ROLLING 60-DAY (MEAN REVERSION SIGNALS)', fontsize=13,
                 color='#FFB000', fontweight='bold', pad=15)
    ax.set_ylabel('Z-Score (s)', fontsize=11)
    ax.set_ylim(-4, 4)
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000',
              fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "03_zscore.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


def plot_combined_dashboard(df: pd.DataFrame, spread: pd.Series,
                            zscore: pd.Series, result: dict):
    """Generate a combined 4-panel dashboard plot."""
    setup_bloomberg_style()
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))

    # ── Panel 1: Price Series ──
    ax1 = axes[0, 0]
    ax1.plot(df.index, df[TICKER_A] / df[TICKER_A].iloc[0] * 100,
             color='#00FF00', linewidth=0.8, label='HDFC Bank')
    ax1.plot(df.index, df[TICKER_B] / df[TICKER_B].iloc[0] * 100,
             color='#FF6600', linewidth=0.8, label='ICICI Bank')
    ax1.set_title('NORMALIZED PRICES (BASE=100)', color='#FFB000', fontweight='bold')
    ax1.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylabel('Indexed Price', fontsize=9)

    # ── Panel 2: Spread ──
    ax2 = axes[0, 1]
    mean_s = spread.mean()
    std_s = spread.std()
    ax2.plot(spread.index, spread, color='#00BFFF', linewidth=0.8)
    ax2.axhline(mean_s, color='#FFB000', linewidth=0.8, linestyle='--')
    ax2.axhline(mean_s + 2 * std_s, color='#FF0000', linewidth=0.6, linestyle='--', alpha=0.7)
    ax2.axhline(mean_s - 2 * std_s, color='#00FF00', linewidth=0.6, linestyle='--', alpha=0.7)
    ax2.fill_between(spread.index, mean_s + 2 * std_s, mean_s - 2 * std_s,
                     color='#FFB000', alpha=0.05)
    ax2.set_title('SPREAD (OLS RESIDUAL)', color='#FFB000', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylabel('Spread (INR)', fontsize=9)

    # ── Panel 3: Z-Score ──
    ax3 = axes[1, 0]
    ax3.plot(zscore.index, zscore, color='#00BFFF', linewidth=0.8)
    ax3.axhline(2.0, color='#FF0000', linewidth=1, linestyle='--')
    ax3.axhline(-2.0, color='#00FF00', linewidth=1, linestyle='--')
    ax3.axhline(0, color='#FFB000', linewidth=0.6, linestyle='-', alpha=0.5)
    ax3.fill_between(zscore.index, 2.0, zscore.clip(lower=2.0), color='#FF0000', alpha=0.15)
    ax3.fill_between(zscore.index, -2.0, zscore.clip(upper=-2.0), color='#00FF00', alpha=0.15)
    ax3.set_title('Z-SCORE (60-DAY ROLLING)', color='#FFB000', fontweight='bold')
    ax3.set_ylim(-4, 4)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylabel('Z-Score (s)', fontsize=9)

    # ── Panel 4: Statistics ──
    ax4 = axes[1, 1]
    ax4.axis('off')
    stats_text = (
        f"{'=' * 40}\n"
        f"  COINTEGRATION REPORT\n"
        f"{'=' * 40}\n\n"
        f"  Pair:           {TICKER_A} / {TICKER_B}\n"
        f"  Period:         {LOOKBACK_YEARS} years ({len(df)} days)\n\n"
        f"  -- Engle-Granger Test --\n"
        f"  T-Statistic:    {result['t_stat']:.4f}\n"
        f"  P-Value:        {result['p_value']:.6f}\n\n"
        f"  -- ADF on Residuals --\n"
        f"  ADF Statistic:  {result['adf_stat']:.4f}\n"
        f"  P-Value:        {result['adf_pvalue']:.6f}\n\n"
        f"  -- Hedge Ratio --\n"
        f"  Beta (OLS):     {result['beta']:.6f}\n"
        f"  Alpha (Intcpt): {result['alpha']:.4f}\n\n"
        f"  -- Spread Stats --\n"
        f"  Mean:           {spread.mean():.4f}\n"
        f"  Std Dev:        {spread.std():.4f}\n"
        f"  Current Z:      {zscore.dropna().iloc[-1]:.4f}\n\n"
        f"  ==> {result['verdict']}\n"
        f"{'=' * 40}"
    )
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             color='#FFB000',
             bbox=dict(boxstyle='square', facecolor='#0C0C0C', edgecolor='#333333'))

    fig.suptitle('PAIRS TRADING TERMINAL | COINTEGRATION ANALYSIS',
                 fontsize=15, color='#FFB000', fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    filepath = os.path.join(OUTPUT_DIR, "04_dashboard.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


# -----------------------------------------------------------------
# 6. Main Execution
# -----------------------------------------------------------------
def main():
    print("\n" + "#" * 60)
    print("  QUANTITATIVE PAIRS TRADING SYSTEM")
    print("  Phase 2 | Task 4: Cointegration Analysis")
    print("#" * 60 + "\n")

    # Step 1: Fetch data
    df = fetch_data()

    # Step 2: Cointegration test (includes OLS hedge ratio internally)
    result = run_cointegration_test(df)

    # Step 3: Compute spread and Z-score
    spread = result['spread']
    zscore = compute_zscore(spread)

    # Step 4: Half-life of mean reversion
    half_life = compute_half_life(spread)

    # Step 5: Generate all plots
    print("\n[PLOTTING] Generating Bloomberg-style visualizations...")
    plot_price_series(df)
    plot_spread(spread)
    plot_zscore(zscore)
    plot_combined_dashboard(df, spread, zscore, result)

    # Step 6: Summary
    print("\n" + "=" * 60)
    print("  TASK 4 COMPLETE")
    print("=" * 60)
    print(f"  Plots saved to: {OUTPUT_DIR}/")
    print(f"  Files: 01_price_series.png, 02_spread.png,")
    print(f"         03_zscore.png, 04_dashboard.png")
    print("=" * 60 + "\n")

    return df, result, spread, zscore, half_life


if __name__ == "__main__":
    df, result, spread, zscore, half_life = main()
