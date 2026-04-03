"""
Task 12: Tearsheet Generator
===============================
Generate a comprehensive PDF-like tearsheet using QuantStats.
This is what you present to capital allocators — the full picture
of your strategy's risk-adjusted performance.

Metrics included: Sharpe, Sortino, Kurtosis, monthly return heatmaps,
rolling Sharpe, drawdown analysis, and distribution of returns.
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Force UTF-8 output on Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=UserWarning, module='quantstats')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alpha.cointegration import setup_bloomberg_style, OUTPUT_DIR
from risk.metrics import generate_risk_report


# -----------------------------------------------------------------
# Tearsheet Generation using QuantStats
# -----------------------------------------------------------------
def generate_quantstats_tearsheet(equity_curve: pd.Series, 
                                  benchmark: pd.Series = None,
                                  output_file: str = None):
    """
    Generate a full QuantStats tearsheet as HTML.
    
    This produces a massive report with:
    - Monthly returns heatmap
    - Rolling Sharpe ratio
    - Drawdown analysis
    - Distribution of returns
    - All key risk metrics
    """
    try:
        import quantstats as qs
    except ImportError:
        print("[ERROR] QuantStats not installed. Run: pip install quantstats")
        return None
    
    if output_file is None:
        output_file = os.path.join(OUTPUT_DIR, "11_quantstats_tearsheet.html")
    
    # Convert equity curve to returns
    returns = equity_curve.pct_change().dropna()
    
    # Ensure index is DatetimeIndex
    if not isinstance(returns.index, pd.DatetimeIndex):
        returns.index = pd.to_datetime(returns.index)
    
    print(f"\n[TEARSHEET] Generating QuantStats report...")
    print(f"            Output: {output_file}")
    
    try:
        qs.reports.html(returns, benchmark=benchmark, output=output_file,
                        title="Pairs Trading Strategy - HDFC/ICICI")
        print(f"[TEARSHEET] HTML tearsheet saved: {output_file}")
    except Exception as e:
        print(f"[TEARSHEET] QuantStats HTML failed: {e}")
        print(f"[TEARSHEET] Generating custom tearsheet instead...")
        generate_custom_tearsheet(equity_curve, returns)
    
    return output_file


# -----------------------------------------------------------------
# Custom Tearsheet (Fallback)
# -----------------------------------------------------------------
def generate_custom_tearsheet(equity_curve: pd.Series, 
                              returns: pd.Series = None):
    """
    Generate a custom multi-page tearsheet using matplotlib.
    Bloomberg Terminal aesthetic. No dependencies beyond matplotlib.
    """
    if returns is None:
        returns = equity_curve.pct_change().dropna()
    
    report = generate_risk_report(equity_curve)
    setup_bloomberg_style()
    
    fig = plt.figure(figsize=(18, 24))
    gs = fig.add_gridspec(6, 2, hspace=0.4, wspace=0.3)
    
    # ── 1. Equity Curve ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(equity_curve.index, equity_curve, color='#00FF88', linewidth=1.0)
    ax1.fill_between(equity_curve.index, equity_curve.iloc[0], equity_curve,
                     where=equity_curve >= equity_curve.iloc[0],
                     color='#00FF00', alpha=0.06)
    ax1.fill_between(equity_curve.index, equity_curve.iloc[0], equity_curve,
                     where=equity_curve < equity_curve.iloc[0],
                     color='#FF0000', alpha=0.06)
    ax1.axhline(equity_curve.iloc[0], color='#FFB000', linewidth=0.5, linestyle='--', alpha=0.5)
    ax1.set_title('EQUITY CURVE', fontsize=12, color='#FFB000', fontweight='bold')
    ax1.set_ylabel('Portfolio Value (INR)', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ── 2. Drawdown ──
    ax2 = fig.add_subplot(gs[1, :])
    dd = report['drawdown_series']
    ax2.fill_between(dd.index, 0, dd, color='#FF0000', alpha=0.3)
    ax2.plot(dd.index, dd, color='#FF0000', linewidth=0.7)
    ax2.set_title(f'DRAWDOWN (Max: {report["max_drawdown"]:.2f}%)',
                  fontsize=12, color='#FF0000', fontweight='bold')
    ax2.set_ylabel('Drawdown %', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # ── 3. Daily Returns Distribution ──
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.hist(returns * 100, bins=50, color='#00BFFF', alpha=0.7, edgecolor='#0C0C0C')
    ax3.axvline(0, color='#FFB000', linewidth=0.8, linestyle='-')
    mean_r = returns.mean() * 100
    ax3.axvline(mean_r, color='#00FF00', linewidth=1, linestyle='--',
                label=f'Mean: {mean_r:.3f}%')
    ax3.set_title('DAILY RETURNS DISTRIBUTION', fontsize=11, color='#FFB000', fontweight='bold')
    ax3.set_xlabel('Return %', fontsize=9)
    ax3.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # ── 4. Rolling Sharpe (60-day) ──
    ax4 = fig.add_subplot(gs[2, 1])
    rolling_sharpe = (returns.rolling(60).mean() / returns.rolling(60).std()) * np.sqrt(252)
    ax4.plot(rolling_sharpe.index, rolling_sharpe, color='#00FF88', linewidth=0.8)
    ax4.axhline(0, color='#FF0000', linewidth=0.6, linestyle='--', alpha=0.5)
    ax4.axhline(1, color='#FFB000', linewidth=0.6, linestyle='--', alpha=0.5)
    ax4.set_title('ROLLING SHARPE (60-DAY)', fontsize=11, color='#FFB000', fontweight='bold')
    ax4.set_ylabel('Sharpe Ratio', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # ── 5. Monthly Returns Heatmap ──
    ax5 = fig.add_subplot(gs[3, :])
    monthly = returns.resample('ME').apply(lambda x: (1 + x).prod() - 1) * 100
    if len(monthly) > 0:
        monthly_df = pd.DataFrame({
            'Year': monthly.index.year,
            'Month': monthly.index.month,
            'Return': monthly.values
        })
        pivot = monthly_df.pivot_table(values='Return', index='Year', columns='Month')
        pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                        'Jul','Aug','Sep','Oct','Nov','Dec'][:len(pivot.columns)]
        
        # Simple heatmap using imshow
        data = pivot.values
        im = ax5.imshow(data, cmap='RdYlGn', aspect='auto', vmin=-5, vmax=5)
        ax5.set_xticks(range(len(pivot.columns)))
        ax5.set_xticklabels(pivot.columns, fontsize=8)
        ax5.set_yticks(range(len(pivot.index)))
        ax5.set_yticklabels(pivot.index, fontsize=8)
        
        # Add text annotations
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                if j < data.shape[1] and not np.isnan(data[i, j]):
                    color = '#000000' if abs(data[i, j]) < 3 else '#FFFFFF'
                    ax5.text(j, i, f'{data[i, j]:.1f}%', ha='center', va='center',
                            fontsize=7, color=color)
        
        plt.colorbar(im, ax=ax5, shrink=0.6)
    ax5.set_title('MONTHLY RETURNS HEATMAP (%)', fontsize=11, color='#FFB000', fontweight='bold')
    
    # ── 6. Cumulative Returns ──
    ax6 = fig.add_subplot(gs[4, 0])
    cum_returns = (1 + returns).cumprod() - 1
    ax6.plot(cum_returns.index, cum_returns * 100, color='#00FF88', linewidth=0.8)
    ax6.axhline(0, color='#FFB000', linewidth=0.5, linestyle='--', alpha=0.5)
    ax6.set_title('CUMULATIVE RETURNS', fontsize=11, color='#FFB000', fontweight='bold')
    ax6.set_ylabel('Return %', fontsize=9)
    ax6.grid(True, alpha=0.3)
    
    # ── 7. Key Metrics Panel ──
    ax7 = fig.add_subplot(gs[4, 1])
    ax7.axis('off')
    metrics_text = (
        f"{'=' * 35}\n"
        f"  KEY METRICS\n"
        f"{'=' * 35}\n\n"
        f"  Total Return:    {report['total_return']:>8.2f}%\n"
        f"  Ann. Return:     {report['annualized_return']:>8.2f}%\n"
        f"  Sharpe Ratio:    {report['sharpe_ratio']:>8.4f}\n"
        f"  Sortino Ratio:   {report['sortino_ratio']:>8.4f}\n"
        f"  Calmar Ratio:    {report['calmar_ratio']:>8.4f}\n\n"
        f"  Max Drawdown:    {report['max_drawdown']:>8.2f}%\n"
        f"  99% VaR:         {report['var_99']:>8.2f}%\n"
        f"  99% CVaR:        {report['expected_shortfall_99']:>8.2f}%\n\n"
        f"  Kurtosis:        {report['kurtosis']:>8.4f}\n"
        f"  Skewness:        {report['skewness']:>8.4f}\n"
        f"  Win Rate:        {report['win_rate']:>8.1f}%\n"
        f"{'=' * 35}"
    )
    ax7.text(0.05, 0.95, metrics_text, transform=ax7.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             color='#FFB000',
             bbox=dict(boxstyle='square', facecolor='#0C0C0C', edgecolor='#333333'))
    
    # ── 8. Rolling Volatility ──
    ax8 = fig.add_subplot(gs[5, 0])
    rolling_vol = returns.rolling(60).std() * np.sqrt(252) * 100
    ax8.plot(rolling_vol.index, rolling_vol, color='#FF6600', linewidth=0.8)
    ax8.fill_between(rolling_vol.index, 0, rolling_vol, color='#FF6600', alpha=0.15)
    ax8.set_title('ROLLING ANNUALIZED VOLATILITY (60-DAY)', fontsize=10,
                  color='#FFB000', fontweight='bold')
    ax8.set_ylabel('Volatility %', fontsize=9)
    ax8.grid(True, alpha=0.3)
    
    # ── 9. QQ Plot equivalent - Top/Bottom Days ──
    ax9 = fig.add_subplot(gs[5, 1])
    sorted_returns = returns.sort_values() * 100
    worst_10 = sorted_returns.head(10)
    best_10 = sorted_returns.tail(10)
    
    positions = range(10)
    ax9.barh(positions, worst_10.values, color='#FF0000', alpha=0.7, height=0.4)
    ax9.barh([p + 0.4 for p in positions], best_10.values[::-1], color='#00FF00', alpha=0.7, height=0.4)
    ax9.set_yticks([p + 0.2 for p in positions])
    ax9.set_yticklabels([f'#{i+1}' for i in range(10)], fontsize=8)
    ax9.set_title('TOP/BOTTOM 10 DAYS', fontsize=10, color='#FFB000', fontweight='bold')
    ax9.set_xlabel('Return %', fontsize=9)
    ax9.axvline(0, color='#FFB000', linewidth=0.5)
    ax9.grid(True, alpha=0.3)
    
    fig.suptitle('STRATEGY TEARSHEET | PAIRS TRADING (HDFC/ICICI)',
                 fontsize=16, color='#FFB000', fontweight='bold', y=1.01)
    
    filepath = os.path.join(OUTPUT_DIR, "12_tearsheet.png")
    plt.savefig(filepath, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"\n[TEARSHEET] Custom tearsheet saved: {filepath}")
    
    return filepath


# -----------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------
def main():
    print("\n" + "#" * 60)
    print("  QUANTITATIVE PAIRS TRADING SYSTEM")
    print("  Phase 4 | Task 12: Tearsheet Generation")
    print("#" * 60 + "\n")
    
    # Run full pipeline: fetch data -> Kalman -> backtest -> tearsheet
    from alpha.cointegration import fetch_data, compute_zscore
    from alpha.kalman_filter import run_kalman_filter
    from backtester.engine import BacktestEngine
    from risk.metrics import generate_risk_report, print_risk_report
    
    # Fetch and process
    df = fetch_data()
    kalman_alpha, kalman_beta, kalman_spread, beta_std = run_kalman_filter(df)
    zscore = compute_zscore(kalman_spread)
    
    # Run backtest
    engine = BacktestEngine(
        initial_capital=1_000_000.0,
        position_size=100,
        entry_z=2.0, exit_z=0.0, stop_z=4.0
    )
    results = engine.run(df, kalman_spread, zscore, kalman_beta)
    
    # Generate risk report
    equity = results['equity_curve']
    report = generate_risk_report(equity)
    print_risk_report(report)
    
    # Generate tearsheets
    generate_quantstats_tearsheet(equity)
    generate_custom_tearsheet(equity)
    
    print("\n" + "=" * 60)
    print("  PHASE 4 COMPLETE (Tasks 10, 11, 12)")
    print("=" * 60)
    print(f"  Files: {OUTPUT_DIR}/")
    print(f"    11_quantstats_tearsheet.html")
    print(f"    12_tearsheet.png")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
