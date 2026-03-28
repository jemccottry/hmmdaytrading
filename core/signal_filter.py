"""
core/signal_filter.py — Quality gate between backtest results and Claude.

This module is the token budget enforcer:
  - If the HMM consensus doesn't reach threshold → skip (no backtest)
  - If the backtest doesn't meet quality gates → skip (no Claude call)
  - Only on a double pass do we hand off to the AI evaluator

All logic here is pure Python. Zero API calls, zero tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config import (
    ENTRY_CONSENSUS_THRESH, MIN_LAYERS_AGREE,
    BACKTEST_MIN_WIN_RATE, BACKTEST_MIN_PROFIT_FACTOR, BACKTEST_MAX_DRAWDOWN,
    MAX_CONCURRENT_TRADES, ALLOW_SHORTS,
)
from core.hmm_engine import ConsensusResult
from core.backtester import BacktestResult


@dataclass
class FilterResult:
    symbol: str
    passed: bool
    stage: str              # "consensus", "backtest", "risk", "passed"
    reason: str
    direction: Optional[str] = None      # "LONG" or "SHORT" if passed
    consensus: Optional[ConsensusResult] = None
    backtest: Optional[BacktestResult] = None


def check_consensus(result: ConsensusResult) -> tuple[bool, str, Optional[str]]:
    """
    Stage 1: Does the HMM consensus justify even running a backtest?

    Returns (passes, reason, direction)
    """
    score = result.consensus_score
    n = result.n_agreeing

    if result.is_long_signal:
        return True, f"Long signal: score={score:+.4f} layers={n}/{result.n_layers}", "LONG"

    if result.is_short_signal:
        if not ALLOW_SHORTS:
            return (
                False,
                f"Short signal detected ({score:+.4f}) but shorts are disabled. "
                f"Enable with /shorts on (requires Kraken margin trading).",
                None,
            )
        return True, f"Short signal: score={score:+.4f} layers={n}/{result.n_layers}", "SHORT"

    if abs(score) >= ENTRY_CONSENSUS_THRESH:
        return (
            False,
            f"Score {score:+.4f} meets threshold but only {n}/{result.n_layers} layers agree (need {MIN_LAYERS_AGREE})",
            None,
        )

    return False, f"Score {score:+.4f} below threshold {ENTRY_CONSENSUS_THRESH}", None


def check_backtest(bt: BacktestResult, direction: str) -> tuple[bool, str]:
    """
    Stage 2: Does the backtest meet the quality gates?

    Returns (passes, reason)
    """
    failures = []

    if bt.win_rate < BACKTEST_MIN_WIN_RATE:
        failures.append(
            f"win_rate {bt.win_rate*100:.1f}% < {BACKTEST_MIN_WIN_RATE*100:.0f}%"
        )

    if bt.profit_factor < BACKTEST_MIN_PROFIT_FACTOR:
        failures.append(
            f"profit_factor {bt.profit_factor:.2f} < {BACKTEST_MIN_PROFIT_FACTOR}"
        )

    if bt.max_drawdown_pct < BACKTEST_MAX_DRAWDOWN:
        failures.append(
            f"max_drawdown {bt.max_drawdown_pct:.1f}% < {BACKTEST_MAX_DRAWDOWN}%"
        )

    # Must have had at least 5 trades to be statistically meaningful
    n_trades = len([t for t in bt.trades if t.pnl is not None])
    if n_trades < 5:
        failures.append(f"only {n_trades} trades in backtest window (need ≥5)")

    if failures:
        return False, " | ".join(failures)

    return (
        True,
        f"WR={bt.win_rate*100:.1f}% PF={bt.profit_factor:.2f} DD={bt.max_drawdown_pct:.1f}%",
    )


def check_risk(
    n_open_positions: int,
    free_capital: float,
    position_size_pct: float,
    is_paused: bool,
    is_in_cooldown: bool,
    daily_loss_hit: bool,
) -> tuple[bool, str]:
    """
    Stage 3: Risk / operational checks before allowing a trade.

    Returns (passes, reason)
    """
    if is_paused:
        return False, "System is paused"

    if daily_loss_hit:
        return False, "Daily loss limit reached"

    if is_in_cooldown:
        return False, "Pair is in cooldown"

    if n_open_positions >= MAX_CONCURRENT_TRADES:
        return False, f"Max concurrent trades reached ({MAX_CONCURRENT_TRADES})"

    min_capital_needed = free_capital * position_size_pct
    if min_capital_needed < 5.0:
        return False, f"Insufficient free capital (${free_capital:.2f})"

    return True, f"Risk OK: {n_open_positions}/{MAX_CONCURRENT_TRADES} open, ${free_capital:.2f} free"


def apply_filter(
    consensus: ConsensusResult,
    backtest: BacktestResult,
    n_open_positions: int,
    free_capital: float,
    position_size_pct: float,
    is_paused: bool = False,
    in_cooldown: bool = False,
    daily_loss_hit: bool = False,
) -> FilterResult:
    """
    Run all three stages. Returns a FilterResult describing whether
    this signal should proceed to Claude evaluation.

    Only returns passed=True when ALL three stages pass.
    """
    symbol = consensus.symbol

    # Stage 1: Consensus
    cons_ok, cons_reason, direction = check_consensus(consensus)
    if not cons_ok:
        return FilterResult(
            symbol=symbol, passed=False, stage="consensus",
            reason=cons_reason, consensus=consensus,
        )

    # Stage 2: Backtest quality
    bt_ok, bt_reason = check_backtest(backtest, direction)
    if not bt_ok:
        return FilterResult(
            symbol=symbol, passed=False, stage="backtest",
            reason=bt_reason, direction=direction,
            consensus=consensus, backtest=backtest,
        )

    # Stage 3: Risk
    risk_ok, risk_reason = check_risk(
        n_open_positions, free_capital, position_size_pct,
        is_paused, in_cooldown, daily_loss_hit,
    )
    if not risk_ok:
        return FilterResult(
            symbol=symbol, passed=False, stage="risk",
            reason=risk_reason, direction=direction,
            consensus=consensus, backtest=backtest,
        )

    return FilterResult(
        symbol=symbol, passed=True, stage="passed",
        reason=f"[consensus] {cons_reason} | [backtest] {bt_reason} | [risk] {risk_reason}",
        direction=direction,
        consensus=consensus,
        backtest=backtest,
    )
