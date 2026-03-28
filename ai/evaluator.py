"""
ai/evaluator.py — Claude strategy evaluator via OpenRouter.

Tokens are only spent here — called exclusively after signal_filter passes.
Builds a structured context from live account state, backtest results,
and HMM signal data, then asks Claude to evaluate and size the trade.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI

from config import OPENROUTER_API_KEY, OPENROUTER_MODEL, POSITION_SIZE_PCT, MAX_CONCURRENT_TRADES
from core.hmm_engine import ConsensusResult
from core.backtester import BacktestResult


@dataclass
class EvaluationResult:
    symbol: str
    direction: str
    recommendation: str         # "STRONG_BUY" | "BUY" | "HOLD" | "SKIP" | "STRONG_SELL" | "SELL"
    suggested_size_usd: float
    suggested_size_pct: float   # Of free capital
    rationale: str              # Claude's explanation (1-3 sentences)
    risk_notes: str             # Any specific risk flags
    confidence_label: str       # "High" | "Medium" | "Low"
    raw_response: str           # Full Claude response for logging


def _build_context(
    symbol: str,
    direction: str,
    consensus: ConsensusResult,
    backtest: BacktestResult,
    bank: float,
    free_capital: float,
    open_positions: list[dict],
    daily_pnl: float,
    strategy_params: dict,
) -> str:
    """Build the structured context string sent to Claude."""

    open_pos_lines = []
    capital_in_trades = 0.0
    for p in open_positions:
        entry = p.get("entry_price", 0)
        current = consensus.current_price if p["pair"] == symbol else 0
        pnl_str = ""
        if current and entry:
            pnl_pct = ((current - entry) / entry * 100) if p["direction"] == "LONG" else ((entry - current) / entry * 100)
            pnl_str = f" | unrealized: {pnl_pct:+.2f}%"
        capital_in_trades += p.get("size_usd", 0)
        open_pos_lines.append(
            f"  - {p['pair']} {p['direction']} ${p.get('size_usd', 0):.2f} "
            f"entry={entry:,.2f}{pnl_str} "
            f"(held {p.get('entry_time', 'unknown')})"
        )

    open_pos_text = "\n".join(open_pos_lines) if open_pos_lines else "  None"

    # Layer breakdown
    layer_lines = []
    for ln, lr in consensus.layer_results.items():
        dir_word = "Bullish" if lr.hmm_direction > 0 else ("Bearish" if lr.hmm_direction < 0 else "Flat")
        layer_lines.append(
            f"  - {lr.label}: HMM={dir_word} @ {lr.hmm_confidence:.0%} conf | "
            f"indicators={lr.ind_score:+.3f} | blended={lr.score:+.3f} [weight {lr.weight:.0%}]"
        )

    bt = backtest
    n_trades = len([t for t in bt.trades if t.pnl is not None])

    context = f"""
=== TRADE EVALUATION REQUEST ===
Symbol    : {symbol}
Direction : {direction}
Timestamp : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

--- ACCOUNT STATE ---
Total bank         : ${bank:,.2f}
Free capital       : ${free_capital:,.2f}
Capital in trades  : ${capital_in_trades:,.2f}
Open positions     : {len(open_positions)} / {MAX_CONCURRENT_TRADES} max
Daily P&L          : ${daily_pnl:+,.2f}

Open positions:
{open_pos_text}

--- SIGNAL ANALYSIS ---
Multi-TF consensus : {consensus.consensus_score:+.4f}
Layers agreeing    : {consensus.n_agreeing} / {consensus.n_layers}
Intraday HMM dir   : {'Bullish' if consensus.intraday_hmm_direction > 0 else 'Bearish' if consensus.intraday_hmm_direction < 0 else 'Flat'}
Current price      : ${consensus.current_price:,.2f}

Timeframe breakdown:
{chr(10).join(layer_lines)}

--- BACKTEST RESULTS (last {strategy_params.get('backtest_days', 30)} days) ---
Total trades  : {n_trades}
Win rate      : {bt.win_rate*100:.1f}%
Avg win       : {bt.avg_win_pct:+.2f}%
Avg loss      : {bt.avg_loss_pct:+.2f}%
Profit factor : {bt.profit_factor:.2f}
Max drawdown  : {bt.max_drawdown_pct:.2f}%
Sharpe ratio  : {bt.sharpe_ratio:.3f}
Total return  : {bt.total_return_pct:+.2f}%
Avg hold      : {bt.avg_hold_bars:.1f} bars ({bt.avg_hold_bars * 15 / 60:.1f}h)
Exit breakdown: {json.dumps(bt.exit_reasons)}

--- RISK PARAMETERS ---
Stop loss     : {strategy_params.get('stop_loss_pct', 0.012)*100:.1f}%  → SL at ${consensus.current_price * (1 - strategy_params.get('stop_loss_pct', 0.012)):,.2f}
Take profit   : {strategy_params.get('take_profit_pct', 0.025)*100:.1f}% → TP at ${consensus.current_price * (1 + strategy_params.get('take_profit_pct', 0.025)):,.2f}
Trailing stop : {strategy_params.get('trailing_stop_pct', 0.008)*100:.1f}% (activates after {strategy_params.get('trailing_activate_pct', 0.01)*100:.1f}% gain)
Default size  : {POSITION_SIZE_PCT*100:.0f}% of free capital = ${free_capital * POSITION_SIZE_PCT:,.2f}
""".strip()

    return context


_SYSTEM_PROMPT = """You are a quantitative trading analyst evaluating a cryptocurrency day trade on Kraken Pro.

You receive structured data including: account state, multi-timeframe HMM signal analysis, backtest statistics, and risk parameters.

Your job is to evaluate whether to take this trade and suggest appropriate position sizing.

Respond in this EXACT JSON format (no markdown, no extra text):
{
  "recommendation": "STRONG_BUY" | "BUY" | "HOLD" | "SKIP" | "SELL" | "STRONG_SELL",
  "suggested_size_pct": <float 0-100, percentage of free capital>,
  "rationale": "<1-3 sentences explaining the key reason for your recommendation>",
  "risk_notes": "<specific risk flags or 'None'>",
  "confidence_label": "High" | "Medium" | "Low"
}

Guidelines:
- STRONG_BUY/STRONG_SELL: High confidence, all signals aligned, good backtest metrics
- BUY/SELL: Moderate confidence, most signals aligned
- HOLD: Mixed signals, marginally passing thresholds — wait for better entry
- SKIP: Backtest is weak, account overextended, or risk/reward unfavorable
- suggested_size_pct: Consider account concentration risk. With $200 bank, 3 trades at 15% each = $30/trade is reasonable. Scale down if daily P&L is negative or if account is small.
- Be concise and direct. No filler language."""


def evaluate_trade(
    symbol: str,
    direction: str,
    consensus: ConsensusResult,
    backtest: BacktestResult,
    bank: float,
    free_capital: float,
    open_positions: list[dict],
    daily_pnl: float,
    strategy_params: dict,
) -> EvaluationResult:
    """
    Call Claude via OpenRouter to evaluate a trade signal.

    This is the only function in the codebase that spends tokens.
    Only called after signal_filter.apply_filter() returns passed=True.
    """
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    context = _build_context(
        symbol, direction, consensus, backtest,
        bank, free_capital, open_positions, daily_pnl, strategy_params,
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        temperature=0.2,
        max_tokens=400,
    )

    raw = response.choices[0].message.content.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract JSON block if Claude wrapped it
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            data = {
                "recommendation": "SKIP",
                "suggested_size_pct": 0,
                "rationale": "Failed to parse Claude response.",
                "risk_notes": "Evaluation error — defaulting to SKIP.",
                "confidence_label": "Low",
            }

    rec = data.get("recommendation", "SKIP")
    size_pct = float(data.get("suggested_size_pct", POSITION_SIZE_PCT * 100)) / 100
    size_usd = free_capital * size_pct

    return EvaluationResult(
        symbol=symbol,
        direction=direction,
        recommendation=rec,
        suggested_size_usd=round(size_usd, 2),
        suggested_size_pct=size_pct,
        rationale=data.get("rationale", ""),
        risk_notes=data.get("risk_notes", "None"),
        confidence_label=data.get("confidence_label", "Medium"),
        raw_response=raw,
    )


def evaluate_exit(
    symbol: str,
    position: dict,
    current_price: float,
    consensus_score: float,
    bank: float,
    daily_pnl: float,
) -> EvaluationResult:
    """
    Evaluate whether to manually exit an open position on request.
    Used when the user sends /exit <pair> via Telegram.
    """
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    direction = position.get("direction", "LONG")
    entry_price = position.get("entry_price", current_price)
    pnl_pct = (
        (current_price - entry_price) / entry_price * 100
        if direction == "LONG"
        else (entry_price - current_price) / entry_price * 100
    )
    size_usd = position.get("size_usd", 0)

    context = f"""
=== EXIT EVALUATION REQUEST ===
Symbol       : {symbol}
Direction    : {direction}
Entry price  : ${entry_price:,.2f}
Current price: ${current_price:,.2f}
Unrealized   : {pnl_pct:+.2f}%
Position size: ${size_usd:.2f}
Consensus now: {consensus_score:+.4f}
Bank         : ${bank:,.2f}
Daily P&L    : ${daily_pnl:+,.2f}

The user is manually requesting an exit evaluation.
Should we exit now or hold?
""".strip()

    system = """You are evaluating whether to exit an open crypto day trade.
Respond in EXACT JSON:
{
  "recommendation": "EXIT_NOW" | "HOLD",
  "suggested_size_pct": 100,
  "rationale": "<1-2 sentences>",
  "risk_notes": "<flags or 'None'>",
  "confidence_label": "High" | "Medium" | "Low"
}"""

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": context},
        ],
        temperature=0.2,
        max_tokens=200,
    )

    raw = response.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"recommendation": "HOLD", "rationale": "Parse error.", "risk_notes": "None", "confidence_label": "Low"}

    return EvaluationResult(
        symbol=symbol,
        direction=direction,
        recommendation=data.get("recommendation", "HOLD"),
        suggested_size_usd=size_usd,
        suggested_size_pct=1.0,
        rationale=data.get("rationale", ""),
        risk_notes=data.get("risk_notes", "None"),
        confidence_label=data.get("confidence_label", "Medium"),
        raw_response=raw,
    )


def build_daily_summary(
    bank: float,
    daily_pnl: float,
    open_positions: list[dict],
    completed_trades_today: list[dict],
    scan_count: int,
    signals_fired: int,
) -> str:
    """
    Generate a daily summary via Claude. Called once per day in FULL mode.
    Returns a plain-text summary string for Telegram.
    """
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    trades_summary = json.dumps(completed_trades_today[-10:], default=str) if completed_trades_today else "None"

    context = f"""
Daily trading summary:
Bank: ${bank:,.2f}
Daily P&L: ${daily_pnl:+,.2f}
Open positions: {len(open_positions)}
Scans run today: {scan_count}
Signals fired today: {signals_fired}
Completed trades today: {trades_summary}

Write a concise 3-5 sentence daily summary covering: P&L performance,
notable trades, market conditions implied by the signals, and any
recommendations for tomorrow. Plain text, no markdown.
""".strip()

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": context}],
        temperature=0.3,
        max_tokens=250,
    )
    return response.choices[0].message.content.strip()
