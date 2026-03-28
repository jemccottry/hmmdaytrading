"""
trading/risk_manager.py — Position sizing and hard risk limits.

Claude's suggestions are soft recommendations. This module enforces
hard limits that cannot be overridden regardless of Claude's output.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import (
    POSITION_SIZE_PCT, MAX_CONCURRENT_TRADES,
    STOP_LOSS_PCT, TAKE_PROFIT_PCT, TRAILING_STOP_PCT, TRAILING_ACTIVATE_PCT,
    USE_LEVERAGE, MAX_LEVERAGE, LEVERAGE_CONFIDENCE_THRESH,
)
from ai.evaluator import EvaluationResult


@dataclass
class SizedTrade:
    symbol: str
    direction: str
    size_usd: float           # Final approved size
    size_pct: float           # As % of free capital
    entry_price: float
    stop_loss_price: float
    take_profit_price: float
    leverage: float
    claude_suggested_pct: float   # What Claude recommended
    claude_adjusted: bool         # True if we overrode Claude


# Hard limits — these override everything
_MIN_TRADE_USD = 5.0      # Never trade less than $5
_MAX_TRADE_PCT = 0.30     # Never put more than 30% of free capital in one trade
_MAX_TOTAL_EXPOSURE = 0.80  # Never have more than 80% of bank deployed


def compute_trade_size(
    evaluation: EvaluationResult,
    free_capital: float,
    bank: float,
    open_positions: list[dict],
    entry_price: float,
    hmm_confidence: float = 0.5,
) -> SizedTrade:
    """
    Determine the final trade size, respecting:
      1. Claude's suggestion (soft)
      2. Config POSITION_SIZE_PCT (default)
      3. Hard limits (always enforced)
    """
    direction = evaluation.direction
    claude_pct = evaluation.suggested_size_pct
    adjusted = False

    # Start from Claude's suggestion
    size_pct = claude_pct

    # Hard cap: never exceed 30% of free capital per trade
    if size_pct > _MAX_TRADE_PCT:
        size_pct = _MAX_TRADE_PCT
        adjusted = True

    # Hard cap: total exposure across all positions ≤ 80% of bank
    current_deployed = sum(p.get("size_usd", 0) for p in open_positions)
    max_new = bank * _MAX_TOTAL_EXPOSURE - current_deployed
    if max_new <= 0:
        size_pct = 0.0
        adjusted = True
    elif free_capital * size_pct > max_new:
        size_pct = max_new / free_capital
        adjusted = True

    # Minimum trade size
    size_usd = free_capital * size_pct
    if 0 < size_usd < _MIN_TRADE_USD:
        size_usd = _MIN_TRADE_USD
        size_pct = size_usd / free_capital
        adjusted = True
    elif size_usd <= 0:
        size_usd = 0.0
        size_pct = 0.0

    # Leverage (only if enabled in config)
    leverage = 1.0
    if USE_LEVERAGE and hmm_confidence >= LEVERAGE_CONFIDENCE_THRESH:
        lev_range = MAX_LEVERAGE - 1.0
        lev_factor = (hmm_confidence - LEVERAGE_CONFIDENCE_THRESH) / (1.0 - LEVERAGE_CONFIDENCE_THRESH)
        leverage = min(1.0 + lev_factor * lev_range, MAX_LEVERAGE)

    # Compute SL/TP prices
    if direction == "LONG":
        sl_price = entry_price * (1 - STOP_LOSS_PCT)
        tp_price = entry_price * (1 + TAKE_PROFIT_PCT)
    else:
        sl_price = entry_price * (1 + STOP_LOSS_PCT)
        tp_price = entry_price * (1 - TAKE_PROFIT_PCT)

    return SizedTrade(
        symbol=evaluation.symbol,
        direction=direction,
        size_usd=round(size_usd, 2),
        size_pct=round(size_pct, 4),
        entry_price=entry_price,
        stop_loss_price=round(sl_price, 4),
        take_profit_price=round(tp_price, 4),
        leverage=round(leverage, 2),
        claude_suggested_pct=claude_pct,
        claude_adjusted=adjusted,
    )


def can_open_trade(
    n_open: int,
    free_capital: float,
    bank: float,
    open_positions: list[dict],
) -> tuple[bool, str]:
    """
    Quick pre-check before calling Claude at all.
    Returns (allowed, reason).
    """
    if n_open >= MAX_CONCURRENT_TRADES:
        return False, f"At max concurrent trades ({MAX_CONCURRENT_TRADES})"

    if free_capital < _MIN_TRADE_USD:
        return False, f"Free capital ${free_capital:.2f} below minimum ${_MIN_TRADE_USD}"

    current_deployed = sum(p.get("size_usd", 0) for p in open_positions)
    if current_deployed >= bank * _MAX_TOTAL_EXPOSURE:
        return False, f"Total exposure {current_deployed/bank*100:.0f}% at or above {_MAX_TOTAL_EXPOSURE*100:.0f}% limit"

    return True, "OK"


def compute_unrealized_pnl(position: dict, current_price: float) -> float:
    """Return current unrealized P&L in USD for an open position."""
    entry = position.get("entry_price", current_price)
    size_usd = position.get("size_usd", 0)
    amount = size_usd / entry if entry > 0 else 0

    if position.get("direction") == "LONG":
        return (current_price - entry) * amount
    else:
        return (entry - current_price) * amount


def should_trail_stop(
    position: dict,
    current_price: float,
    high_since_entry: float,
    low_since_entry: float,
) -> tuple[bool, float]:
    """
    Check if trailing stop should trigger.
    Returns (should_exit, exit_price).
    """
    entry = position["entry_price"]
    direction = position["direction"]

    if direction == "LONG":
        unrealized_pct = (current_price - entry) / entry
        if unrealized_pct >= TRAILING_ACTIVATE_PCT:
            trail_price = high_since_entry * (1 - TRAILING_STOP_PCT)
            if current_price <= trail_price:
                return True, trail_price
    else:
        unrealized_pct = (entry - current_price) / entry
        if unrealized_pct >= TRAILING_ACTIVATE_PCT:
            trail_price = low_since_entry * (1 + TRAILING_STOP_PCT)
            if current_price >= trail_price:
                return True, trail_price

    return False, 0.0


def check_sl_tp(
    position: dict,
    current_price: float,
    bar_high: float,
    bar_low: float,
) -> tuple[bool, float, str]:
    """
    Check if stop-loss or take-profit is hit on the current bar.
    Returns (triggered, exit_price, reason).
    """
    sl = position.get("stop_loss", 0)
    tp = position.get("take_profit", 0)
    direction = position.get("direction", "LONG")

    if direction == "LONG":
        if sl and bar_low <= sl:
            return True, sl, "STOP-LOSS"
        if tp and bar_high >= tp:
            return True, tp, "TAKE-PROFIT"
    else:
        if sl and bar_high >= sl:
            return True, sl, "STOP-LOSS"
        if tp and bar_low <= tp:
            return True, tp, "TAKE-PROFIT"

    return False, 0.0, ""
