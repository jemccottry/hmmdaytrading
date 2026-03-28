"""
core/backtester.py — Intraday backtesting engine + signal generation.

Ported from notebook Cells 9 & 10. Runs entirely in Python — no API
calls, no Claude tokens. Used as the quality gate before any signal
is passed to the AI evaluator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from config import (
    ENTRY_CONSENSUS_THRESH, EXIT_CONSENSUS_THRESH, MIN_LAYERS_AGREE,
    STOP_LOSS_PCT, TAKE_PROFIT_PCT, TRAILING_STOP_PCT, TRAILING_ACTIVATE_PCT,
    MAX_HOLD_BARS, COOLDOWN_BARS, POSITION_SIZE_PCT, USE_LEVERAGE, MAX_LEVERAGE,
    LEVERAGE_CONFIDENCE_THRESH,
)

# Capital comes from live account balance at runtime — this is only the backtest default
_DEFAULT_CAPITAL = 10_000.0


# ============================================================
# Data classes
# ============================================================

@dataclass
class TradeRecord:
    entry_date: pd.Timestamp
    entry_price: float
    direction: str          # "LONG" or "SHORT"
    leverage: float
    confidence: float
    consensus: float
    invest_amount: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    reason: Optional[str] = None
    hold_bars: Optional[int] = None

    @property
    def is_winner(self) -> bool:
        return self.pnl is not None and self.pnl > 0


@dataclass
class BacktestResult:
    symbol: str
    final_capital: float
    initial_capital: float
    trades: list[TradeRecord] = field(default_factory=list)
    equity_curve: Optional[pd.DataFrame] = None

    # Computed metrics (populated by compute_metrics())
    total_return_pct: float = 0.0
    win_rate: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    avg_hold_bars: float = 0.0
    n_longs: int = 0
    n_shorts: int = 0
    exit_reasons: dict = field(default_factory=dict)

    # Gate result
    passes_gate: bool = False
    gate_failure_reason: str = ""

    def compute_metrics(self) -> "BacktestResult":
        """Compute all performance metrics from the trade list."""
        completed = [t for t in self.trades if t.pnl is not None]
        if not completed:
            return self

        wins = [t for t in completed if t.is_winner]
        losses = [t for t in completed if not t.is_winner]

        self.total_return_pct = (self.final_capital - self.initial_capital) / self.initial_capital * 100
        self.win_rate = len(wins) / len(completed)
        self.avg_win_pct = float(np.mean([t.pnl_pct for t in wins])) if wins else 0.0
        self.avg_loss_pct = float(np.mean([t.pnl_pct for t in losses])) if losses else 0.0
        self.avg_hold_bars = float(np.mean([t.hold_bars for t in completed]))
        self.n_longs = sum(1 for t in completed if t.direction == "LONG")
        self.n_shorts = sum(1 for t in completed if t.direction == "SHORT")

        gross_profit = sum(t.pnl for t in wins) if wins else 0.0
        gross_loss = abs(sum(t.pnl for t in losses)) if losses else 0.0
        self.profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0.0

        # Max drawdown from equity curve
        if self.equity_curve is not None and len(self.equity_curve) > 0:
            eq = self.equity_curve["equity"]
            peak = eq.cummax()
            dd = (eq - peak) / peak * 100
            self.max_drawdown_pct = float(dd.min())

            # Sharpe (annualized, 15m bars)
            bars_per_year = 365 * 24 * 4
            ret = eq.pct_change().dropna()
            if ret.std() > 0:
                self.sharpe_ratio = float((ret.mean() / ret.std()) * np.sqrt(bars_per_year))

        # Exit reason counts
        reasons: dict[str, int] = defaultdict(int)
        for t in completed:
            if t.reason:
                reasons[t.reason] += 1
        self.exit_reasons = dict(reasons)

        return self

    def to_dict(self) -> dict:
        """Serializable summary for logging and Claude context."""
        return {
            "symbol": self.symbol,
            "total_return_pct": round(self.total_return_pct, 3),
            "win_rate": round(self.win_rate * 100, 1),
            "avg_win_pct": round(self.avg_win_pct, 3),
            "avg_loss_pct": round(self.avg_loss_pct, 3),
            "profit_factor": round(self.profit_factor, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "total_trades": len([t for t in self.trades if t.pnl is not None]),
            "n_longs": self.n_longs,
            "n_shorts": self.n_shorts,
            "avg_hold_bars": round(self.avg_hold_bars, 1),
            "avg_hold_hours": round(self.avg_hold_bars * 15 / 60, 1),
            "exit_reasons": self.exit_reasons,
            "passes_gate": self.passes_gate,
            "gate_failure_reason": self.gate_failure_reason,
        }


# ============================================================
# Signal Generation
# ============================================================

def generate_signals(
    df: pd.DataFrame,
    entry_thresh: float = ENTRY_CONSENSUS_THRESH,
    exit_thresh: float = EXIT_CONSENSUS_THRESH,
    min_layers: int = MIN_LAYERS_AGREE,
    cooldown: int = COOLDOWN_BARS,
) -> pd.DataFrame:
    """
    Add signal column to an intraday DataFrame that already has
    consensus scores and hmm_direction columns.

    signal values:
       1  = enter long
      -1  = enter short
       2  = exit long (consensus flip)
      -2  = exit short (consensus flip)
       0  = hold / no action
    """
    d = df.copy()
    d["signal"] = 0
    d["signal_reason"] = ""

    last_exit_bar = -cooldown - 1

    for i in range(1, len(d)):
        consensus = d.iloc[i]["consensus"]
        n_agree = d.iloc[i]["n_layers_agree"]
        hmm_dir = d.iloc[i].get("hmm_direction", 0)

        bars_since_exit = i - last_exit_bar
        in_cooldown = bars_since_exit < cooldown

        if (consensus > entry_thresh
                and n_agree >= min_layers
                and hmm_dir >= 0
                and not in_cooldown):
            d.iloc[i, d.columns.get_loc("signal")] = 1
            d.iloc[i, d.columns.get_loc("signal_reason")] = f"LONG c={consensus:.3f} {n_agree}L"

        elif (consensus < -entry_thresh
              and n_agree >= min_layers
              and hmm_dir <= 0
              and not in_cooldown):
            d.iloc[i, d.columns.get_loc("signal")] = -1
            d.iloc[i, d.columns.get_loc("signal_reason")] = f"SHORT c={consensus:.3f} {n_agree}L"

        elif consensus < exit_thresh and d.iloc[i - 1].get("consensus", 0) >= exit_thresh:
            d.iloc[i, d.columns.get_loc("signal")] = 2
            d.iloc[i, d.columns.get_loc("signal_reason")] = "EXIT-LONG flip"
            last_exit_bar = i

        elif consensus > -exit_thresh and d.iloc[i - 1].get("consensus", 0) <= -exit_thresh:
            d.iloc[i, d.columns.get_loc("signal")] = -2
            d.iloc[i, d.columns.get_loc("signal_reason")] = "EXIT-SHORT flip"
            last_exit_bar = i

    return d


# ============================================================
# Backtester
# ============================================================

def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    initial_capital: float = _DEFAULT_CAPITAL,
    position_size_pct: float = POSITION_SIZE_PCT,
    stop_loss: float = STOP_LOSS_PCT,
    take_profit: float = TAKE_PROFIT_PCT,
    trailing_stop: float = TRAILING_STOP_PCT,
    trailing_activate: float = TRAILING_ACTIVATE_PCT,
    max_hold: int = MAX_HOLD_BARS,
    use_leverage: bool = USE_LEVERAGE,
    max_leverage: float = MAX_LEVERAGE,
    lev_conf_thresh: float = LEVERAGE_CONFIDENCE_THRESH,
) -> BacktestResult:
    """
    Simulate day trading on a signal-annotated intraday DataFrame.

    Requires columns: close, high, low, signal, hmm_confidence, consensus.
    Supports long and short positions with full risk management.
    """
    capital = initial_capital
    trades: list[TradeRecord] = []
    equity_rows: list[dict] = []

    position_type = 0
    position_size = 0.0
    entry_price = 0.0
    entry_bar = 0
    highest_since_entry = 0.0
    lowest_since_entry = float("inf")
    current_leverage = 1.0
    current_trade: Optional[TradeRecord] = None

    def close_trade(bar_idx: int, price: float, reason: str) -> None:
        nonlocal capital, position_type, position_size, entry_price, current_trade

        if current_trade is None:
            return

        if position_type == 1:
            pnl = (price - entry_price) * position_size
            pnl_pct = (price - entry_price) / entry_price * 100
        else:
            pnl = (entry_price - price) * position_size
            pnl_pct = (entry_price - price) / entry_price * 100

        actual_capital_used = position_size * entry_price / current_leverage
        capital += actual_capital_used + pnl

        current_trade.exit_date = df.index[bar_idx]
        current_trade.exit_price = price
        current_trade.pnl = pnl
        current_trade.pnl_pct = pnl_pct
        current_trade.reason = reason
        current_trade.hold_bars = bar_idx - entry_bar
        trades.append(current_trade)

        position_type = 0
        position_size = 0.0
        entry_price = 0.0
        current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        price = float(row["close"])
        high = float(row["high"])
        low = float(row["low"])
        signal = int(row["signal"])

        # ── Manage open position ─────────────────────────────────────
        if position_type != 0:
            bars_held = i - entry_bar

            if position_type == 1:  # Long
                highest_since_entry = max(highest_since_entry, high)
                unrealized_pct = (price - entry_price) / entry_price

                # Stop-loss (check low)
                if (low - entry_price) / entry_price <= -stop_loss:
                    close_trade(i, entry_price * (1 - stop_loss), "STOP-LOSS")
                    continue

                # Take-profit (check high)
                if (high - entry_price) / entry_price >= take_profit:
                    close_trade(i, entry_price * (1 + take_profit), "TAKE-PROFIT")
                    continue

                # Trailing stop
                if unrealized_pct >= trailing_activate:
                    trail_price = highest_since_entry * (1 - trailing_stop)
                    if low <= trail_price:
                        close_trade(i, trail_price, "TRAILING-STOP")
                        continue

            elif position_type == -1:  # Short
                lowest_since_entry = min(lowest_since_entry, low)
                unrealized_pct = (entry_price - price) / entry_price

                # Stop-loss (price goes up)
                if (entry_price - high) / entry_price <= -stop_loss:
                    close_trade(i, entry_price * (1 + stop_loss), "STOP-LOSS")
                    continue

                # Take-profit (price goes down)
                if (entry_price - low) / entry_price >= take_profit:
                    close_trade(i, entry_price * (1 - take_profit), "TAKE-PROFIT")
                    continue

                # Trailing stop
                if unrealized_pct >= trailing_activate:
                    trail_price = lowest_since_entry * (1 + trailing_stop)
                    if high >= trail_price:
                        close_trade(i, trail_price, "TRAILING-STOP")
                        continue

            # Max hold (force exit)
            if bars_held >= max_hold:
                close_trade(i, price, "MAX-HOLD")
                continue

            # Signal-based exit
            if position_type == 1 and signal in [-1, 2]:
                close_trade(i, price, "SIGNAL-EXIT")
                continue
            elif position_type == -1 and signal in [1, -2]:
                close_trade(i, price, "SIGNAL-EXIT")
                continue

        # ── Open new position ────────────────────────────────────────
        if position_type == 0 and signal in [1, -1]:
            current_leverage = 1.0
            conf = float(row.get("hmm_confidence", 0.5))

            if use_leverage and conf >= lev_conf_thresh:
                lev_range = max_leverage - 1.0
                lev_factor = (conf - lev_conf_thresh) / (1.0 - lev_conf_thresh)
                current_leverage = min(1.0 + lev_factor * lev_range, max_leverage)

            invest = capital * position_size_pct * current_leverage
            position_size = invest / price
            capital -= invest / current_leverage  # lock actual capital

            position_type = signal
            entry_price = price
            entry_bar = i
            highest_since_entry = high
            lowest_since_entry = low

            current_trade = TradeRecord(
                entry_date=df.index[i],
                entry_price=price,
                direction="LONG" if signal == 1 else "SHORT",
                leverage=current_leverage,
                confidence=conf,
                consensus=float(row.get("consensus", 0.0)),
                invest_amount=invest,
            )

        # ── Mark-to-market equity ────────────────────────────────────
        if position_type == 1:
            mtm = capital + position_size * price
        elif position_type == -1:
            mtm = capital + position_size * (2 * entry_price - price)
        else:
            mtm = capital

        equity_rows.append({"date": df.index[i], "equity": mtm, "position": position_type})

    # Close any remaining position at end of data
    if position_type != 0:
        close_trade(len(df) - 1, float(df.iloc[-1]["close"]), "END-OF-DATA")

    equity_df = pd.DataFrame(equity_rows).set_index("date") if equity_rows else None

    result = BacktestResult(
        symbol=symbol,
        final_capital=capital,
        initial_capital=initial_capital,
        trades=trades,
        equity_curve=equity_df,
    )
    return result.compute_metrics()
