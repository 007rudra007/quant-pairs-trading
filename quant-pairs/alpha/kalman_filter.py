"""
Task 6: Kalman Filter for Dynamic Hedge Ratio
===============================================
The "Final Boss" touch. Instead of a static OLS hedge ratio
(1 share of HDFC for beta shares of ICICI), the Kalman Filter
dynamically updates the hedge ratio tick-by-tick as the 
relationship evolves.

Why this matters:
- OLS gives you ONE number for the entire 5-year window
- Kalman gives you a LIVING number that adapts to regime shifts
- This is what institutional desks actually use
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pykalman import KalmanFilter

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alpha.cointegration import (
    fetch_data, compute_hedge_ratio, compute_spread, compute_zscore,
    setup_bloomberg_style, OUTPUT_DIR, TICKER_A, TICKER_B
)

# Force UTF-8 output on Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*ConvergenceWarning.*')


# -----------------------------------------------------------------
# 1. Kalman Filter Implementation
# -----------------------------------------------------------------
def run_kalman_filter(df: pd.DataFrame, ticker_a: str = TICKER_A,
                      ticker_b: str = TICKER_B) -> tuple:
    """
    Estimate the time-varying hedge ratio using a Kalman Filter.
    
    State-space model:
        State:       beta(t) = beta(t-1) + w(t)     [hedge ratio is a random walk]
        Observation: y(t) = beta(t) * x(t) + v(t)   [price_A = beta * price_B + noise]
    
    The Kalman Filter optimally estimates beta(t) at each time step,
    minimizing the prediction error.
    
    Returns:
        kalman_beta: pd.Series of time-varying hedge ratios
        kalman_alpha: pd.Series of time-varying intercepts
        spread: pd.Series of Kalman-filtered spread
    """
    y = df[ticker_a].values  # dependent variable
    x = df[ticker_b].values  # independent variable

    # State: [intercept, slope/hedge_ratio]
    # We model BOTH the intercept and slope as time-varying
    n_obs = len(y)

    # Observation matrix: y(t) = [1, x(t)] * [alpha(t), beta(t)]'
    obs_mat = np.column_stack([np.ones(n_obs), x])
    obs_mat = obs_mat[:, np.newaxis, :]  # Shape: (n_obs, 1, 2)

    print(f"\n[KALMAN] Running Kalman Filter on {n_obs} observations...")
    print(f"         State: [a(t), b(t)] -- dynamic intercept and hedge ratio")

    # Initialize Kalman Filter
    kf = KalmanFilter(
        n_dim_obs=1,                   # 1 observable (price_A)
        n_dim_state=2,                 # 2 states (intercept, slope)
        initial_state_mean=np.array([0, 1]),  # Start with beta=1
        initial_state_covariance=np.eye(2) * 1.0,
        transition_matrices=np.eye(2),  # Random walk state transition
        observation_matrices=obs_mat,
        observation_covariance=np.eye(1) * 1.0,
        transition_covariance=np.eye(2) * 0.01,  # Controls smoothness of beta
        em_vars=['observation_covariance',
                 'transition_covariance']
    )

    # Run EM algorithm to learn noise parameters, then filter
    print("[KALMAN] Running EM algorithm to learn noise parameters...")
    kf = kf.em(y.reshape(-1, 1), n_iter=10)

    print("[KALMAN] Running forward filter...")
    state_means, state_covariances = kf.filter(y.reshape(-1, 1))

    # Extract time-varying parameters
    kalman_alpha = pd.Series(state_means[:, 0], index=df.index, name='Kalman Alpha')
    kalman_beta = pd.Series(state_means[:, 1], index=df.index, name='Kalman Beta')

    # Compute Kalman-filtered spread
    kalman_spread = df[ticker_a] - kalman_beta * df[ticker_b] - kalman_alpha
    kalman_spread.name = 'Kalman Spread'

    # State uncertainty (standard deviation of beta estimate)
    beta_std = pd.Series(
        np.sqrt(state_covariances[:, 1, 1]),
        index=df.index,
        name='Beta Uncertainty'
    )

    print(f"\n[KALMAN] Results:")
    print(f"         Initial beta: {kalman_beta.iloc[60]:.6f} (after warmup)")
    print(f"         Final beta:   {kalman_beta.iloc[-1]:.6f}")
    print(f"         Beta Range:   [{kalman_beta.iloc[60:].min():.4f}, {kalman_beta.iloc[60:].max():.4f}]")
    print(f"         Beta Std:     {kalman_beta.iloc[60:].std():.6f}")
    print(f"         Current beta uncertainty: +/-{beta_std.iloc[-1]:.6f}")

    return kalman_alpha, kalman_beta, kalman_spread, beta_std


# -----------------------------------------------------------------
# 2. Compare OLS vs Kalman Hedge Ratio
# -----------------------------------------------------------------
def compare_hedge_ratios(df: pd.DataFrame, ols_beta: float,
                         kalman_beta: pd.Series, beta_std: pd.Series):
    """Plot OLS static hedge ratio vs Kalman dynamic hedge ratio."""
    setup_bloomberg_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    # Skip first 60 observations (Kalman warmup)
    kb = kalman_beta.iloc[60:]
    bs = beta_std.iloc[60:]

    ax.plot(kb.index, kb, color='#00FF88', linewidth=1.0,
            label=f'Kalman beta (current: {kb.iloc[-1]:.4f})', alpha=0.9)

    # Kalman uncertainty band (+/-2s)
    ax.fill_between(kb.index, kb - 2 * bs, kb + 2 * bs,
                    color='#00FF88', alpha=0.08, label='+/-2s confidence')

    # Static OLS line
    ax.axhline(ols_beta, color='#FF0000', linewidth=1.5, linestyle='--',
               label=f'OLS beta (static: {ols_beta:.4f})', alpha=0.8)

    ax.set_title('HEDGE RATIO | OLS (STATIC) vs KALMAN FILTER (DYNAMIC)',
                 fontsize=13, color='#FFB000', fontweight='bold', pad=15)
    ax.set_ylabel('Hedge Ratio (beta)', fontsize=11, color='#FFB000')
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000',
              fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "07_kalman_hedge_ratio.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"\n[PLOT] Saved: {filepath}")


def plot_kalman_spread(ols_spread: pd.Series, kalman_spread: pd.Series):
    """Compare OLS spread vs Kalman-filtered spread."""
    setup_bloomberg_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # ── OLS Spread ──
    mean_ols = ols_spread.mean()
    std_ols = ols_spread.std()
    ax1.plot(ols_spread.index, ols_spread, color='#FF6600', linewidth=0.7, alpha=0.9)
    ax1.axhline(mean_ols, color='#FFB000', linewidth=0.6, linestyle='--')
    ax1.axhline(mean_ols + 2 * std_ols, color='#FF0000', linewidth=0.5, linestyle='--', alpha=0.5)
    ax1.axhline(mean_ols - 2 * std_ols, color='#00FF00', linewidth=0.5, linestyle='--', alpha=0.5)
    ax1.set_title('OLS SPREAD (STATIC HEDGE RATIO)', fontsize=11,
                  color='#FF6600', fontweight='bold')
    ax1.set_ylabel('Spread (INR)', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # ── Kalman Spread ──
    ks = kalman_spread.iloc[60:]  # Skip warmup
    mean_k = ks.mean()
    std_k = ks.std()
    ax2.plot(ks.index, ks, color='#00FF88', linewidth=0.7, alpha=0.9)
    ax2.axhline(mean_k, color='#FFB000', linewidth=0.6, linestyle='--')
    ax2.axhline(mean_k + 2 * std_k, color='#FF0000', linewidth=0.5, linestyle='--', alpha=0.5)
    ax2.axhline(mean_k - 2 * std_k, color='#00FF00', linewidth=0.5, linestyle='--', alpha=0.5)
    ax2.set_title('KALMAN FILTERED SPREAD (DYNAMIC HEDGE RATIO)', fontsize=11,
                  color='#00FF88', fontweight='bold')
    ax2.set_ylabel('Spread (INR)', fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('OLS vs KALMAN | SPREAD QUALITY COMPARISON',
                 fontsize=13, color='#FFB000', fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    filepath = os.path.join(OUTPUT_DIR, "08_kalman_spread_comparison.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


def plot_kalman_zscore(kalman_zscore: pd.Series):
    """Plot Kalman-filtered Z-score with trading signals."""
    setup_bloomberg_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    kz = kalman_zscore.iloc[120:]  # Skip warmup (60 for Kalman + 60 for rolling)

    ax.plot(kz.index, kz, color='#00FF88', linewidth=0.8, alpha=0.9)
    ax.axhline(2.0, color='#FF0000', linewidth=1.2, linestyle='--', label='SHORT (+2s)')
    ax.axhline(-2.0, color='#00FF00', linewidth=1.2, linestyle='--', label='LONG (-2s)')
    ax.axhline(0, color='#FFB000', linewidth=0.5, alpha=0.5)

    ax.fill_between(kz.index, 2.0, kz.clip(lower=2.0), color='#FF0000', alpha=0.15)
    ax.fill_between(kz.index, -2.0, kz.clip(upper=-2.0), color='#00FF00', alpha=0.15)

    ax.set_title('KALMAN FILTERED Z-SCORE | FINAL BOSS SIGNAL GENERATOR',
                 fontsize=13, color='#FFB000', fontweight='bold', pad=15)
    ax.set_ylabel('Z-Score (s)', fontsize=11)
    ax.set_ylim(-4, 4)
    ax.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000',
              fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "09_kalman_zscore.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


# -----------------------------------------------------------------
# 3. Main Execution
# -----------------------------------------------------------------
def main():
    print("\n" + "#" * 60)
    print("  QUANTITATIVE PAIRS TRADING SYSTEM")
    print("  Phase 2 | Task 6: Kalman Filter (Dynamic Hedge Ratio)")
    print("#" * 60 + "\n")

    # Fetch data and compute OLS baseline (from Task 4)
    df = fetch_data()
    ols_alpha, ols_beta, _ = compute_hedge_ratio(df)
    ols_spread = compute_spread(df, ols_alpha, ols_beta)

    # Run Kalman Filter
    kalman_alpha, kalman_beta, kalman_spread, beta_std = run_kalman_filter(df)

    # Compute Kalman Z-score
    kalman_zscore = compute_zscore(kalman_spread)

    # Generate plots
    print("\n[PLOTTING] Generating Kalman Filter visualizations...")
    compare_hedge_ratios(df, ols_beta, kalman_beta, beta_std)
    plot_kalman_spread(ols_spread, kalman_spread)
    plot_kalman_zscore(kalman_zscore)

    # Statistical comparison
    ols_std = ols_spread.std()
    kalman_std = kalman_spread.iloc[60:].std()
    print(f"\n[COMPARISON] OLS Spread Std Dev:    {ols_std:.4f}")
    print(f"             Kalman Spread Std Dev: {kalman_std:.4f}")
    print(f"             Improvement:           {(1 - kalman_std/ols_std)*100:.1f}%")
    print(f"             (Lower spread std -> tighter, more reliable mean reversion)")

    print("\n" + "=" * 60)
    print("  TASK 6 COMPLETE")
    print("=" * 60)
    print(f"  Plots saved to: {OUTPUT_DIR}/")
    print(f"  Files: 07_kalman_hedge_ratio.png,")
    print(f"         08_kalman_spread_comparison.png,")
    print(f"         09_kalman_zscore.png")
    print("=" * 60 + "\n")

    return kalman_alpha, kalman_beta, kalman_spread, kalman_zscore


if __name__ == "__main__":
    kalman_alpha, kalman_beta, kalman_spread, kalman_zscore = main()
