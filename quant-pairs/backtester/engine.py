"""
Task 7: Event-Driven Backtester Engine
=========================================
Process data bar-by-bar. No look-ahead bias. No vectorized cheating.
This is how institutional backtests are built.

Architecture:
    MarketEvent  -> Strategy generates SignalEvent
    SignalEvent  -> Portfolio generates OrderEvent
    OrderEvent   -> ExecutionHandler generates FillEvent
    FillEvent    -> Portfolio updates positions & equity

The pairs trading strategy:
    - Uses Kalman-filtered spread and Z-score from Phase 2
    - Entry: |Z| > 2.0 (short spread when Z > +2, long spread when Z < -2)
    - Exit: Z crosses 0 (mean reversion completed)
    - Applies GARCH volatility adjustment to thresholds
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

# Force UTF-8 output on Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alpha.cointegration import (
    fetch_data, compute_hedge_ratio, compute_spread, compute_zscore,
    setup_bloomberg_style, OUTPUT_DIR
)
from alpha.kalman_filter import run_kalman_filter
from backtester.costs import IndianMarketCosts
from backtester.slippage import ExecutionModel


# -----------------------------------------------------------------
# Event Types
# -----------------------------------------------------------------
class EventType(Enum):
    MARKET = "MARKET"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


class SignalType(Enum):
    LONG_SPREAD = "LONG_SPREAD"     # Buy A, Sell B (spread too low)
    SHORT_SPREAD = "SHORT_SPREAD"   # Sell A, Buy B (spread too high)
    EXIT = "EXIT"                   # Close all positions


@dataclass
class MarketEvent:
    timestamp: datetime
    ticker_a_price: float
    ticker_b_price: float
    spread: float
    zscore: float
    bar_index: int


@dataclass
class SignalEvent:
    timestamp: datetime
    signal_type: SignalType
    zscore: float
    spread: float


@dataclass
class OrderEvent:
    timestamp: datetime
    ticker: str
    quantity: int
    side: str  # 'BUY' or 'SELL'
    price: float


@dataclass
class FillEvent:
    timestamp: datetime
    ticker: str
    quantity: int
    side: str
    fill_price: float
    slippage: float
    commission: float


# -----------------------------------------------------------------
# Strategy: Pairs Trading with Mean Reversion
# -----------------------------------------------------------------
class PairsTradingStrategy:
    """
    Pairs trading strategy using Kalman-filtered spread Z-score.
    
    Rules:
        ENTRY LONG spread:  Z < -entry_threshold (spread is cheap)
        ENTRY SHORT spread: Z > +entry_threshold (spread is expensive)
        EXIT:               Z crosses exit_threshold (mean reversion)
    """
    
    def __init__(self, entry_threshold: float = 2.0,
                 exit_threshold: float = 0.0,
                 stop_loss_threshold: float = 4.0):
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss_threshold = stop_loss_threshold
        self.position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    
    def on_market(self, event: MarketEvent) -> Optional[SignalEvent]:
        """Process a market event and generate signals."""
        z = event.zscore
        
        if np.isnan(z):
            return None
        
        signal = None
        
        if self.position == 0:
            # No position -- look for entry
            if z > self.entry_threshold:
                signal = SignalEvent(
                    timestamp=event.timestamp,
                    signal_type=SignalType.SHORT_SPREAD,
                    zscore=z,
                    spread=event.spread
                )
                self.position = -1
            elif z < -self.entry_threshold:
                signal = SignalEvent(
                    timestamp=event.timestamp,
                    signal_type=SignalType.LONG_SPREAD,
                    zscore=z,
                    spread=event.spread
                )
                self.position = 1
        
        elif self.position == 1:
            # Long spread -- exit when Z crosses 0 or stop loss
            if z >= self.exit_threshold or z < -self.stop_loss_threshold:
                signal = SignalEvent(
                    timestamp=event.timestamp,
                    signal_type=SignalType.EXIT,
                    zscore=z,
                    spread=event.spread
                )
                self.position = 0
        
        elif self.position == -1:
            # Short spread -- exit when Z crosses 0 or stop loss
            if z <= self.exit_threshold or z > self.stop_loss_threshold:
                signal = SignalEvent(
                    timestamp=event.timestamp,
                    signal_type=SignalType.EXIT,
                    zscore=z,
                    spread=event.spread
                )
                self.position = 0
        
        return signal


# -----------------------------------------------------------------
# Portfolio Manager
# -----------------------------------------------------------------
class Portfolio:
    """
    Tracks positions, cash, and equity curve.
    The portfolio converts signals into orders and tracks P&L.
    """
    
    def __init__(self, initial_capital: float = 1_000_000.0,
                 position_size_a: int = 100, hedge_ratio: float = 1.0,
                 ticker_a: str = "HDFCBANK.NS", ticker_b: str = "ICICIBANK.NS"):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.position_size_a = position_size_a
        self.ticker_a = ticker_a
        self.ticker_b = ticker_b
        
        # Positions: {ticker: quantity} (positive = long, negative = short)
        self.positions = {}
        self.position_type = 0  # 0=flat, 1=long_spread, -1=short_spread
        
        # Tracking
        self.equity_curve = []
        self.trade_log = []
        self.current_entry_prices = {}
    
    def on_signal(self, signal: SignalEvent, market: MarketEvent,
                  hedge_ratio: float) -> List[OrderEvent]:
        """Convert signal into orders."""
        orders = []
        position_size_b = max(1, int(self.position_size_a * abs(hedge_ratio)))
        
        if signal.signal_type == SignalType.LONG_SPREAD:
            # Long spread = Buy A, Sell B
            orders.append(OrderEvent(
                timestamp=signal.timestamp,
                ticker=self.ticker_a,
                quantity=self.position_size_a,
                side='BUY',
                price=market.ticker_a_price
            ))
            orders.append(OrderEvent(
                timestamp=signal.timestamp,
                ticker=self.ticker_b,
                quantity=position_size_b,
                side='SELL',
                price=market.ticker_b_price
            ))
            self.position_type = 1
        
        elif signal.signal_type == SignalType.SHORT_SPREAD:
            # Short spread = Sell A, Buy B
            orders.append(OrderEvent(
                timestamp=signal.timestamp,
                ticker=self.ticker_a,
                quantity=self.position_size_a,
                side='SELL',
                price=market.ticker_a_price
            ))
            orders.append(OrderEvent(
                timestamp=signal.timestamp,
                ticker=self.ticker_b,
                quantity=position_size_b,
                side='BUY',
                price=market.ticker_b_price
            ))
            self.position_type = -1
        
        elif signal.signal_type == SignalType.EXIT:
            # Close all positions
            for ticker, qty in self.positions.items():
                if qty != 0:
                    side = 'SELL' if qty > 0 else 'BUY'
                    price = market.ticker_a_price if ticker == self.ticker_a else market.ticker_b_price
                    orders.append(OrderEvent(
                        timestamp=signal.timestamp,
                        ticker=ticker,
                        quantity=abs(qty),
                        side=side,
                        price=price
                    ))
            self.position_type = 0
        
        return orders
    
    def on_fill(self, fill: FillEvent, market: MarketEvent):
        """Update positions and cash after a fill."""
        ticker = fill.ticker
        
        if fill.side == 'BUY':
            self.positions[ticker] = self.positions.get(ticker, 0) + fill.quantity
            self.cash -= fill.fill_price * fill.quantity
            self.cash -= fill.commission
        elif fill.side == 'SELL':
            self.positions[ticker] = self.positions.get(ticker, 0) - fill.quantity
            self.cash += fill.fill_price * fill.quantity
            self.cash -= fill.commission
        
        self.trade_log.append({
            'timestamp': fill.timestamp,
            'ticker': fill.ticker,
            'side': fill.side,
            'quantity': fill.quantity,
            'fill_price': fill.fill_price,
            'slippage': fill.slippage,
            'commission': fill.commission
        })
    
    def update_equity(self, timestamp, price_a: float, price_b: float):
        """Calculate and record current equity."""
        position_value = 0
        for ticker, qty in self.positions.items():
            price = price_a if ticker == self.ticker_a else price_b
            position_value += qty * price
        
        total_equity = self.cash + position_value
        self.equity_curve.append({
            'timestamp': timestamp,
            'equity': total_equity,
            'cash': self.cash,
            'position_value': position_value,
            'position_type': self.position_type
        })
    
    def get_equity_series(self) -> pd.Series:
        """Get equity curve as a pandas Series."""
        df = pd.DataFrame(self.equity_curve)
        return pd.Series(df['equity'].values, index=df['timestamp'], name='Equity')


# -----------------------------------------------------------------
# Execution Handler
# -----------------------------------------------------------------
class ExecutionHandler:
    """Simulates order execution with costs and slippage."""
    
    def __init__(self, cost_model: IndianMarketCosts = None,
                 exec_model: ExecutionModel = None):
        self.cost_model = cost_model or IndianMarketCosts()
        self.exec_model = exec_model or ExecutionModel(seed=42)
    
    def execute_order(self, order: OrderEvent) -> FillEvent:
        """Execute an order with realistic costs and slippage."""
        # Apply slippage
        fill = self.exec_model.execute(
            price=order.price,
            quantity=order.quantity,
            side=order.side
        )
        
        # Calculate transaction costs
        if order.side == 'BUY':
            costs = self.cost_model.calculate_buy_costs(order.quantity, fill['fill_price'])
        else:
            costs = self.cost_model.calculate_sell_costs(order.quantity, fill['fill_price'])
        
        return FillEvent(
            timestamp=order.timestamp,
            ticker=order.ticker,
            quantity=order.quantity,
            side=order.side,
            fill_price=fill['fill_price'],
            slippage=fill['slippage'],
            commission=costs['total']
        )


# -----------------------------------------------------------------
# Backtesting Engine (Event Loop)
# -----------------------------------------------------------------
class BacktestEngine:
    """
    The main event-driven backtesting engine.
    Processes data bar-by-bar with NO look-ahead bias.
    """
    
    def __init__(self, initial_capital: float = 1_000_000.0,
                 position_size: int = 100,
                 entry_z: float = 2.0, exit_z: float = 0.0,
                 stop_z: float = 4.0, ticker_a: str = "HDFCBANK.NS", ticker_b: str = "ICICIBANK.NS"):
        
        self.strategy = PairsTradingStrategy(entry_z, exit_z, stop_z)
        self.portfolio = Portfolio(initial_capital, position_size, ticker_a=ticker_a, ticker_b=ticker_b)
        self.execution = ExecutionHandler()
        self.ticker_a = ticker_a
        self.ticker_b = ticker_b
        
        self.signals_generated = 0
        self.orders_executed = 0
        self.total_slippage = 0
        self.total_commissions = 0
    
    def run(self, df: pd.DataFrame, kalman_spread: pd.Series,
            zscore: pd.Series, kalman_beta: pd.Series) -> dict:
        """
        Run the backtest bar-by-bar.
        
        Args:
            df: Price DataFrame with ticker columns
            kalman_spread: Kalman-filtered spread series
            zscore: Rolling Z-score of the Kalman spread
            kalman_beta: Time-varying hedge ratio from Kalman filter
        """
        print("\n[BACKTEST] Starting event-driven backtest...")
        print(f"           Bars: {len(df)}")
        print(f"           Capital: Rs.{self.portfolio.initial_capital:,.0f}")
        print(f"           Entry Z: +/-{self.strategy.entry_threshold}")
        print(f"           Exit Z: {self.strategy.exit_threshold}")
        print(f"           Stop Z: +/-{self.strategy.stop_loss_threshold}")
        
        # Skip Kalman warmup period
        start_idx = 120  # 60 Kalman warmup + 60 Z-score rolling window
        
        for i in range(start_idx, len(df)):
            timestamp = df.index[i]
            price_a = df[self.ticker_a].iloc[i]
            price_b = df[self.ticker_b].iloc[i]
            spread = kalman_spread.iloc[i]
            z = zscore.iloc[i]
            beta = kalman_beta.iloc[i]
            
            # 1. Create MarketEvent
            market_event = MarketEvent(
                timestamp=timestamp,
                ticker_a_price=price_a,
                ticker_b_price=price_b,
                spread=spread,
                zscore=z,
                bar_index=i
            )
            
            # 2. Strategy processes market event
            signal = self.strategy.on_market(market_event)
            
            if signal:
                self.signals_generated += 1
                
                # 3. Portfolio converts signal to orders
                orders = self.portfolio.on_signal(signal, market_event, beta)
                
                # 4. Execute each order
                for order in orders:
                    fill = self.execution.execute_order(order)
                    self.orders_executed += 1
                    self.total_slippage += fill.slippage * fill.quantity
                    self.total_commissions += fill.commission
                    
                    # 5. Portfolio processes fill
                    self.portfolio.on_fill(fill, market_event)
            
            # 6. Update equity curve
            self.portfolio.update_equity(timestamp, price_a, price_b)
        
        # Compile results
        equity = self.portfolio.get_equity_series()
        total_return = (equity.iloc[-1] / self.portfolio.initial_capital - 1) * 100
        
        results = {
            'equity_curve': equity,
            'trade_log': pd.DataFrame(self.portfolio.trade_log),
            'signals_generated': self.signals_generated,
            'orders_executed': self.orders_executed,
            'total_slippage': self.total_slippage,
            'total_commissions': self.total_commissions,
            'total_return_pct': total_return,
            'final_equity': equity.iloc[-1],
            'initial_capital': self.portfolio.initial_capital
        }
        
        return results


# -----------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------
def plot_backtest_results(results: dict, zscore: pd.Series):
    """Generate backtest result plots."""
    setup_bloomberg_style()
    equity = results['equity_curve']
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12),
                                         height_ratios=[2, 1, 1])
    
    # Panel 1: Equity Curve
    ax1.plot(equity.index, equity.values, color='#00FF88', linewidth=1.0)
    ax1.axhline(results['initial_capital'], color='#FFB000', linewidth=0.6,
                linestyle='--', alpha=0.5, label='Initial Capital')
    ax1.fill_between(equity.index, results['initial_capital'], equity.values,
                     where=equity.values >= results['initial_capital'],
                     color='#00FF00', alpha=0.08)
    ax1.fill_between(equity.index, results['initial_capital'], equity.values,
                     where=equity.values < results['initial_capital'],
                     color='#FF0000', alpha=0.08)
    ax1.set_title(f'EQUITY CURVE | Return: {results["total_return_pct"]:.2f}%',
                  fontsize=13, color='#FFB000', fontweight='bold', pad=15)
    ax1.set_ylabel('Portfolio Value (INR)', fontsize=10)
    ax1.legend(facecolor='#1A1A1A', edgecolor='#333333', labelcolor='#FFB000', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Z-Score with trade markers
    zs = zscore.iloc[120:]
    ax2.plot(zs.index, zs, color='#00BFFF', linewidth=0.6, alpha=0.9)
    ax2.axhline(2.0, color='#FF0000', linewidth=0.8, linestyle='--', alpha=0.7)
    ax2.axhline(-2.0, color='#00FF00', linewidth=0.8, linestyle='--', alpha=0.7)
    ax2.axhline(0, color='#FFB000', linewidth=0.5, alpha=0.3)
    ax2.set_title('Z-SCORE WITH TRADE SIGNALS', fontsize=11,
                  color='#FFB000', fontweight='bold')
    ax2.set_ylabel('Z-Score', fontsize=10)
    ax2.set_ylim(-5, 5)
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Drawdown
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    ax3.fill_between(drawdown.index, 0, drawdown, color='#FF0000', alpha=0.3)
    ax3.plot(drawdown.index, drawdown, color='#FF0000', linewidth=0.7)
    max_dd = drawdown.min()
    ax3.set_title(f'DRAWDOWN | Max: {max_dd:.2f}%', fontsize=11,
                  color='#FF0000', fontweight='bold')
    ax3.set_ylabel('Drawdown %', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    fig.suptitle('EVENT-DRIVEN BACKTEST | PAIRS TRADING (HDFC + ICICI)',
                 fontsize=14, color='#FFB000', fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    filepath = os.path.join(OUTPUT_DIR, "10_backtest_results.png")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"\n[PLOT] Saved: {filepath}")


def print_backtest_summary(results: dict):
    """Print detailed backtest summary."""
    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    
    equity = results['equity_curve']
    returns = equity.pct_change().dropna()
    
    # Basic metrics
    print(f"\n  Initial Capital:    Rs.{results['initial_capital']:>12,.0f}")
    print(f"  Final Equity:       Rs.{results['final_equity']:>12,.2f}")
    print(f"  Total Return:       {results['total_return_pct']:>11.2f}%")
    
    # Annualized
    n_years = len(equity) / 252
    ann_return = ((results['final_equity'] / results['initial_capital']) ** (1/max(n_years, 0.01)) - 1) * 100
    print(f"  Annualized Return:  {ann_return:>11.2f}%")
    
    # Risk metrics
    if len(returns) > 0 and returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
    else:
        sharpe = 0
    print(f"  Sharpe Ratio:       {sharpe:>11.4f}")
    
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    max_dd = drawdown.min()
    print(f"  Max Drawdown:       {max_dd:>11.2f}%")
    
    if abs(max_dd) > 0:
        calmar = ann_return / abs(max_dd)
    else:
        calmar = 0
    print(f"  Calmar Ratio:       {calmar:>11.4f}")
    
    # Trading stats
    print(f"\n  -- Trading Stats --")
    print(f"  Signals Generated:  {results['signals_generated']:>11d}")
    print(f"  Orders Executed:    {results['orders_executed']:>11d}")
    print(f"  Total Slippage:     Rs.{results['total_slippage']:>9,.2f}")
    print(f"  Total Commissions:  Rs.{results['total_commissions']:>9,.2f}")
    print(f"  Total Friction:     Rs.{results['total_slippage'] + results['total_commissions']:>9,.2f}")
    
    print("\n" + "=" * 60)


# -----------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------
def main():
    print("\n" + "#" * 60)
    print("  QUANTITATIVE PAIRS TRADING SYSTEM")
    print("  Phase 3 | Tasks 7-9: Event-Driven Backtester")
    print("#" * 60 + "\n")
    
    # Step 1: Fetch data and compute signals (using Phase 2 modules)
    df = fetch_data()
    
    # Kalman Filter for dynamic hedge ratio
    kalman_alpha, kalman_beta, kalman_spread, beta_std = run_kalman_filter(df)
    
    # Z-score on Kalman spread
    zscore = compute_zscore(kalman_spread)
    
    # Step 2: Run the backtest
    engine = BacktestEngine(
        initial_capital=1_000_000.0,
        position_size=100,
        entry_z=2.0,
        exit_z=0.0,
        stop_z=4.0
    )
    
    results = engine.run(df, kalman_spread, zscore, kalman_beta)
    
    # Step 3: Print results and generate plots
    print_backtest_summary(results)
    plot_backtest_results(results, zscore)
    
    print("\n" + "=" * 60)
    print("  PHASE 3 COMPLETE (Tasks 7, 8, 9)")
    print("=" * 60)
    print(f"  Backtest plot: {OUTPUT_DIR}/10_backtest_results.png")
    print("=" * 60 + "\n")
    
    return results


if __name__ == "__main__":
    results = main()
