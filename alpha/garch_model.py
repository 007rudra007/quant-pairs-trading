"""
Task 5: GARCH(1,1) Volatility Model
=====================================
A static Z-score for the spread will blow up your account when market
volatility spikes. This module implements a GARCH(1,1) model on the
spread to create VOLATILITY-ADJUSTED trading thresholds.

Instead of: trigger when spread hits +/-2 static standard deviations
We do:      trigger when spread hits +/-2 CONDITIONAL (GARCH) standard deviations
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from arch import arch_model
from arch.__future__ import reindexing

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


# -----------------------------------------------------------------
# 1. Fit GARCH(1,1) on Spread Returns
# -----------------------------------------------------------------
def fit_garch(spread: pd.Series, p: int = 1, q: int = 1) -> tuple:
    """
    Fit a GARCH(p,q) model on the spread's first differences (returns).
    
    GARCH(1,1):
        var(t) = omega + a1*eps^2(t-1) + b1*var(t-1)
    
    Where:
        omega = long-run variance weight
        a1    = reaction to recent shock (ARCH term)
        b1    = persistence of volatility (GARCH term)
    
    Returns (model_result, conditional_volatility)
    """
    # Work with spread changes (returns)
    spread_returns = spread.diff().dropna()

    # Scale to avoid numerical issues (GARCH works better with larger values)
    scale_factor = spread_returns.std()
    scaled_returns = spread_returns / scale_factor

    print(f"\n[GARCH] Fitting GARCH({p},{q}) on spread returns...")
    print(f"        Sample size: {len(scaled_returns)} observations")
    print(f"        Scale factor: {scale_factor:.4f}")

    # Fit GARCH model
    model = arch_model(
        scaled_returns,
        vol='GARCH',
        p=p, q=q,
        mean='Constant',
        dist='Normal'
    )
    result = model.fit(disp='off', show_warning=False)

    print(f"\n[GARCH] Model Parameters:")
    print(f"        omega:        {result.params.get('omega', 0):.6f}")
    print(f"        alpha[1]:     {result.params.get('alpha[1]', 0):.6f}")
    print(f"        beta[1]:      {result.params.get('beta[1]', 0):.6f}")

    alpha1 = result.params.get('alpha[1]', 0)
    beta1 = result.params.get('beta[1]', 0)
    persistence = alpha1 + beta1
    print(f"        Persistence:  {persistence:.4f} ({'HIGH' if persistence > 0.95 else 'MODERATE' if persistence > 0.8 else 'LOW'})")

    # Get conditional volatility (rescale back)
    conditional_vol = result.conditional_volatility * scale_factor
    conditional_vol.index = spread_returns.index

    print(f"\n[GARCH] Conditional Volatility Stats:")
    print(f"        Mean:    {conditional_vol.mean():.4f}")
    print(f"        Min:     {conditional_vol.min():.4f}")
    print(f"        Max:     {conditional_vol.max():.4f}")
    print(f"        Current: {conditional_vol.iloc[-1]:.4f}")

    return result, conditional_vol


# -----------------------------------------------------------------
# 2. Volatility-Adjusted Z-Score
# -----------------------------------------------------------------
def compute_garch_zscore(spread: pd.Series, conditional_vol: pd.Series,
                         window: int = 60) -> pd.Series:
    """
    Compute volatility-adjusted Z-score using GARCH conditional volatility.
    
    Instead of: Z = (spread - mean) / rolling_std
    We use:     Z = (spread - rolling_mean) / sigma_GARCH(t)
    
    This DYNAMICALLY adjusts thresholds based on current market volatility.
    When vol is high -> bands widen -> fewer false signals.
    When vol is low  -> bands narrow -> more signals in calm markets.
    """
    rolling_mean = spread.rolling(window=window).mean()

    # Align spread to conditional_vol index
    aligned_spread = spread.reindex(conditional_vol.index)
    aligned_mean = rolling_mean.reindex(conditional_vol.index)

    garch_zscore = (aligned_spread - aligned_mean) / conditional_vol
    garch_zscore.name = "GARCH Z-Score"

    return garch_zscore


# -----------------------------------------------------------------
# 3. Visualization
# -----------------------------------------------------------------
def plot_garch_volatility(spread: pd.Series, conditional_vol: pd.Series):
    """Plot spread with GARCH conditional volatility bands."""
    setup_bloomberg_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[2, 1])

    # Align data
    common_idx = spread.index.intersection(conditional_vol.index)
    spread_aligned = spread.loc[common_idx]
    vol_aligned = conditional_vol.loc[common_idx]
    rolling_mean = spread.rolling(60).mean().loc[common_idx]

    # ── Top: Spread with GARCH Bands ──
    ax1.plot(spread_aligned.index, spread_aligned, color='#00BFFF',
             linewidth=0.8, alpha=0.9, label='Spread')
    ax1.plot(rolling_mean.index, rolling_mean, color='#FFB000',
             linewidth=0.8, linestyle='--', alpha=0.7, label='Mean (60d)')

    upper_band = rolling_mean + 2 * vol_aligned
    lower_band = rolling_mean - 2 * vol_aligned

    ax1.plot(upper_band.index, upper_band, color='#FF0000',
             linewidth=0.6, linestyle='--', alpha=0.6, label='+/-2s GARCH')
    ax1.plot(lower_band.index, lower_band, color='#00FF00',
             linewidth=0.6, linestyle='--', alpha=0.6)
    ax1.fill_between(upper_band.index, upper_band, lower_band,
                     color='#FFB000', alpha=0.04)

    ax1.set_title('SPREAD WITH GARCH(1,1) VOLATILITY BANDS', fontsize=13,
                  color='#FFB000', fontweight='bold', pad=15)
    ax1.set_ylabel('Spread (INR)', fontsize=10)
    ax1.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Bottom: Conditional Volatility ──
    ax2.fill_between(vol_aligned.index, 0, vol_aligned, color='#FF6600', alpha=0.3)
    ax2.plot(vol_aligned.index, vol_aligned, color='#FF6600', linewidth=0.8)
    ax2.axhline(vol_aligned.mean(), color='#FFB000', linewidth=0.6, linestyle='--',
                alpha=0.7, label=f'Mean Vol: {vol_aligned.mean():.2f}')
    ax2.set_title('CONDITIONAL VOLATILITY (s_GARCH)', fontsize=11,
                  color='#FFB000', fontweight='bold')
    ax2.set_ylabel('s(t)', fontsize=10)
    ax2.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000', fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "05_garch_volatility.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"\n[PLOT] Saved: {filepath}")


def plot_zscore_comparison(static_zscore: pd.Series, garch_zscore: pd.Series):
    """Compare static Z-score vs GARCH-adjusted Z-score."""
    setup_bloomberg_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # ── Static Z-Score ──
    ax1.plot(static_zscore.index, static_zscore, color='#00BFFF', linewidth=0.7, alpha=0.9)
    ax1.axhline(2.0, color='#FF0000', linewidth=1, linestyle='--')
    ax1.axhline(-2.0, color='#00FF00', linewidth=1, linestyle='--')
    ax1.axhline(0, color='#FFB000', linewidth=0.5, alpha=0.5)
    ax1.fill_between(static_zscore.index, 2.0, static_zscore.clip(lower=2.0),
                     color='#FF0000', alpha=0.15)
    ax1.fill_between(static_zscore.index, -2.0, static_zscore.clip(upper=-2.0),
                     color='#00FF00', alpha=0.15)
    ax1.set_title('STATIC Z-SCORE (WILL FAIL IN HIGH VOL)', fontsize=11,
                  color='#FF6600', fontweight='bold')
    ax1.set_ylim(-4, 4)
    ax1.set_ylabel('Z (static)', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # ── GARCH Z-Score ──
    ax2.plot(garch_zscore.index, garch_zscore, color='#00FF88', linewidth=0.7, alpha=0.9)
    ax2.axhline(2.0, color='#FF0000', linewidth=1, linestyle='--')
    ax2.axhline(-2.0, color='#00FF00', linewidth=1, linestyle='--')
    ax2.axhline(0, color='#FFB000', linewidth=0.5, alpha=0.5)
    ax2.fill_between(garch_zscore.index, 2.0, garch_zscore.clip(lower=2.0),
                     color='#FF0000', alpha=0.15)
    ax2.fill_between(garch_zscore.index, -2.0, garch_zscore.clip(upper=-2.0),
                     color='#00FF00', alpha=0.15)
    ax2.set_title('GARCH(1,1) ADJUSTED Z-SCORE (VOLATILITY-AWARE)', fontsize=11,
                  color='#00FF88', fontweight='bold')
    ax2.set_ylim(-4, 4)
    ax2.set_ylabel('Z (GARCH)', fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('STATIC vs GARCH Z-SCORE | WHY VOLATILITY ADJUSTMENT MATTERS',
                 fontsize=13, color='#FFB000', fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    filepath = os.path.join(OUTPUT_DIR, "06_zscore_comparison.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {filepath}")


# -----------------------------------------------------------------
# 4. Main Execution
# -----------------------------------------------------------------
def main():
    print("\n" + "#" * 60)
    print("  QUANTITATIVE PAIRS TRADING SYSTEM")
    print("  Phase 2 | Task 5: GARCH(1,1) Volatility Model")
    print("#" * 60 + "\n")

    # Fetch data and compute OLS spread (from Task 4)
    df = fetch_data()
    alpha, beta, _ = compute_hedge_ratio(df)
    spread = compute_spread(df, alpha, beta)

    # Compute static Z-score for comparison
    static_zscore = compute_zscore(spread)

    # Fit GARCH model
    garch_result, conditional_vol = fit_garch(spread)

    # Compute GARCH-adjusted Z-score
    garch_zscore = compute_garch_zscore(spread, conditional_vol)

    # Generate plots
    print("\n[PLOTTING] Generating GARCH visualizations...")
    plot_garch_volatility(spread, conditional_vol)
    plot_zscore_comparison(static_zscore, garch_zscore)

    # Signal comparison
    static_signals = (static_zscore.abs() > 2).sum()
    garch_signals = (garch_zscore.abs() > 2).sum()
    print(f"\n[SIGNALS] Static Z > +/-2s triggers:  {static_signals}")
    print(f"          GARCH Z > +/-2s triggers:   {garch_signals}")
    print(f"          Reduction:                   {(1 - garch_signals/max(static_signals,1))*100:.1f}%")
    print(f"          (Fewer false signals in high-volatility regimes)")

    print("\n" + "=" * 60)
    print("  TASK 5 COMPLETE")
    print("=" * 60)
    print(f"  Plots saved to: {OUTPUT_DIR}/")
    print(f"  Files: 05_garch_volatility.png, 06_zscore_comparison.png")
    print("=" * 60 + "\n")

    return garch_result, conditional_vol, garch_zscore


if __name__ == "__main__":
    garch_result, conditional_vol, garch_zscore = main()
