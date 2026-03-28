"""
bot/formatters.py — Telegram message formatters.

All message text lives here. Keeps telegram_bot.py clean.
Uses plain text with minimal formatting (Telegram-safe).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from config import (
    ENTRY_CONSENSUS_THRESH, STOP_LOSS_PCT, TAKE_PROFIT_PCT,
    APPROVAL_WINDOW_SECONDS,
)
from core.signal_filter import FilterResult
from ai.evaluator import EvaluationResult
from trading.risk_manager import SizedTrade


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _dir_icon(direction: str) -> str:
    return "▲ LONG" if direction == "LONG" else "▼ SHORT"


def _rec_icon(rec: str) -> str:
    icons = {
        "STRONG_BUY": "🟢🟢",
        "BUY": "🟢",
        "HOLD": "🟡",
        "SKIP": "⛔",
        "SELL": "🔴",
        "STRONG_SELL": "🔴🔴",
        "EXIT_NOW": "🚪",
    }
    return icons.get(rec, "❓")


# ============================================================
# Trade Proposals
# ============================================================

def trade_proposal(
    filter_result: FilterResult,
    evaluation: EvaluationResult,
    sized: SizedTrade,
    prop_id: str,
    approval_window: int = APPROVAL_WINDOW_SECONDS,
) -> str:
    c = filter_result.consensus
    bt = filter_result.backtest
    minutes = approval_window // 60

    layer_lines = []
    for ln, lr in c.layer_results.items():
        icon = "🟢" if lr.hmm_direction > 0 else ("🔴" if lr.hmm_direction < 0 else "🟡")
        layer_lines.append(
            f"  {icon} {lr.label}: {lr.score:+.3f} ({lr.hmm_confidence:.0%} conf)"
        )

    bt_line = (
        f"WR {bt.win_rate*100:.0f}% | PF {bt.profit_factor:.1f} | "
        f"DD {bt.max_drawdown_pct:.1f}% | {len([t for t in bt.trades if t.pnl is not None])} trades"
        if bt else "No backtest data"
    )

    adj_note = ""
    if sized.claude_adjusted:
        adj_note = f"\n  (Risk manager adjusted from {evaluation.suggested_size_pct*100:.0f}%)"

    return f"""
⚡ TRADE PROPOSAL  [{prop_id}]
{_now()}

Pair     : {c.symbol}
Signal   : {_dir_icon(filter_result.direction)}
Price    : ${c.current_price:,.4f}

SL  → ${sized.stop_loss_price:,.4f}  (-{STOP_LOSS_PCT*100:.1f}%)
TP  → ${sized.take_profit_price:,.4f}  (+{TAKE_PROFIT_PCT*100:.1f}%)

Size     : ${sized.size_usd:.2f}  ({sized.size_pct*100:.1f}% of free capital){adj_note}
Leverage : {sized.leverage:.1f}x

Consensus: {c.consensus_score:+.4f}  ({c.n_agreeing}/{c.n_layers} layers)
{chr(10).join(layer_lines)}

Backtest : {bt_line}

Claude   : {_rec_icon(evaluation.recommendation)} {evaluation.recommendation}
"{evaluation.rationale}"
{f'Risk: {evaluation.risk_notes}' if evaluation.risk_notes and evaluation.risk_notes != 'None' else ''}

Reply within {minutes} min:
  /approve {prop_id}
  /reject {prop_id}
  /verify {prop_id}  ← re-check signal (no tokens)
""".strip()


def proposal_expired(prop_id: str, symbol: str) -> str:
    return f"⏱ Proposal {prop_id} for {symbol} has expired. Signal is stale — no action taken."


def proposal_rejected(prop_id: str, symbol: str) -> str:
    return f"❌ Proposal {prop_id} for {symbol} rejected. Logged."


# ============================================================
# Trade Confirmations
# ============================================================

def trade_opened(sized: SizedTrade, order_id: str, paper: bool) -> str:
    mode = "PAPER" if paper else "LIVE"
    return f"""
✅ TRADE OPENED  [{mode}]
{_now()}

{sized.symbol} {_dir_icon(sized.direction)}
Entry : ${sized.entry_price:,.4f}
Size  : ${sized.size_usd:.2f}
SL    : ${sized.stop_loss_price:,.4f}
TP    : ${sized.take_profit_price:,.4f}
Order : {order_id}
""".strip()


def trade_closed(position: dict, exit_price: float, pnl: float, pnl_pct: float, reason: str, paper: bool) -> str:
    icon = "✅" if pnl > 0 else "❌"
    mode = " [PAPER]" if paper else ""
    return f"""
{icon} TRADE CLOSED{mode}
{_now()}

{position['pair']} {position['direction']}
Entry  : ${position['entry_price']:,.4f}
Exit   : ${exit_price:,.4f}
P&L    : ${pnl:+.2f}  ({pnl_pct:+.2f}%)
Reason : {reason}
""".strip()


# ============================================================
# Status & Info Commands
# ============================================================

def status_message(state: dict) -> str:
    bank = state.get("bank", 0)
    free = state.get("free_capital", 0)
    mode = state.get("mode", "FULL")
    paused = state.get("paused", False)
    daily_pnl = state.get("daily_pnl", 0)
    positions = state.get("open_positions", [])
    last_sync = state.get("last_account_sync", "never")
    shorts_on = state.get("allow_shorts", False)
    scans_on = state.get("scan_notifications", True)

    pos_lines = []
    for p in positions:
        pos_lines.append(
            f"  • {p['pair']} {p['direction']}  ${p.get('size_usd',0):.2f}  "
            f"entry=${p.get('entry_price',0):,.2f}"
        )

    return f"""
📊 ACCOUNT STATUS
{_now()}

Bank        : ${bank:,.2f}
Free capital: ${free:,.2f}
Daily P&L   : ${daily_pnl:+,.2f}
Last sync   : {last_sync}

Mode        : {mode}  {'[PAUSED]' if paused else ''}
Shorts      : {'✅ enabled' if shorts_on else '❌ disabled (LONG only)'}
Scan msgs   : {'✅ on' if scans_on else '🔕 off (proposals still sent)'}
Open trades : {len(positions)} / 3

{chr(10).join(pos_lines) if pos_lines else '  No open positions'}
""".strip()


def open_trades_message(positions: list[dict], prices: dict[str, float]) -> str:
    if not positions:
        return "📭 No open positions."

    lines = [f"📂 OPEN POSITIONS ({len(positions)})  —  {_now()}\n"]
    for p in positions:
        pair = p["pair"]
        direction = p["direction"]
        entry = p.get("entry_price", 0)
        size = p.get("size_usd", 0)
        current = prices.get(pair, 0)

        if current and entry:
            pnl_pct = (current - entry) / entry * 100 if direction == "LONG" else (entry - current) / entry * 100
            pnl_usd = pnl_pct / 100 * size
            icon = "✅" if pnl_pct > 0 else "❌"
            pnl_str = f"{icon} {pnl_pct:+.2f}% (${pnl_usd:+.2f})"
        else:
            pnl_str = "price unavailable"

        lines.append(
            f"{pair}  {_dir_icon(direction)}\n"
            f"  Size: ${size:.2f}  Entry: ${entry:,.4f}\n"
            f"  Now:  ${current:,.4f}  P&L: {pnl_str}\n"
            f"  SL: ${p.get('stop_loss',0):,.4f}  TP: ${p.get('take_profit',0):,.4f}\n"
        )

    return "\n".join(lines).strip()


def scan_summary(n_pairs: int, n_signals: int, top_results: list[dict]) -> str:
    lines = [
        f"🔍 SCAN COMPLETE  —  {_now()}",
        f"Pairs scanned: {n_pairs}  |  Signals: {n_signals}\n",
    ]
    for r in top_results[:5]:
        icon = "🟢" if r["consensus"] > 0 else "🔴"
        lines.append(
            f"{icon} {r['symbol']:12s}  {r['consensus']:+.4f}  {r['n_agreeing']}/4 layers"
        )
    return "\n".join(lines)


def strategy_eval_message(symbol: str, evaluation: EvaluationResult, bt_dict: dict) -> str:
    return f"""
📈 STRATEGY EVAL: {symbol}
{_now()}

Recommendation : {_rec_icon(evaluation.recommendation)} {evaluation.recommendation}
Confidence     : {evaluation.confidence_label}
Size suggested : {evaluation.suggested_size_pct*100:.0f}% (${evaluation.suggested_size_usd:.2f})

{evaluation.rationale}

{f'Risk notes: {evaluation.risk_notes}' if evaluation.risk_notes and evaluation.risk_notes != 'None' else ''}

Backtest (30d):
  WR: {bt_dict.get('win_rate', 0):.1f}%  PF: {bt_dict.get('profit_factor', 0):.2f}
  MaxDD: {bt_dict.get('max_drawdown_pct', 0):.1f}%  Sharpe: {bt_dict.get('sharpe_ratio', 0):.2f}
  Trades: {bt_dict.get('total_trades', 0)}
""".strip()


def verify_result(
    prop_id: str,
    pair: str,
    original_direction: str,
    original_consensus: float,
    original_price: float,
    current_price: float,
    fresh_filter,          # FilterResult
    remaining_secs: int,
) -> str:
    """
    Shows a fresh HMM re-check of a pending proposal.
    Pure Python — no tokens used.
    """
    from core.signal_filter import FilterResult

    remaining_min = remaining_secs // 60
    remaining_sec = remaining_secs % 60

    # Price drift since proposal
    drift_pct = (current_price - original_price) / original_price * 100 if original_price else 0
    drift_str = f"{drift_pct:+.2f}%"
    drift_icon = "✅" if abs(drift_pct) < 0.3 else ("⚠️" if abs(drift_pct) < 1.0 else "🚨")

    # Signal alignment
    fresh_consensus = fresh_filter.consensus.consensus_score if fresh_filter.consensus else 0
    fresh_dir = fresh_filter.direction
    still_aligned = fresh_dir == original_direction
    consensus_delta = fresh_consensus - original_consensus

    if still_aligned and abs(fresh_consensus) >= abs(original_consensus) * 0.8:
        signal_icon = "🟢"
        signal_verdict = "SIGNAL HOLDING — still aligned, confidence intact"
    elif still_aligned:
        signal_icon = "🟡"
        signal_verdict = "SIGNAL WEAKENING — direction same but consensus fading"
    else:
        signal_icon = "🔴"
        signal_verdict = f"SIGNAL REVERSED — now showing {fresh_dir or 'NEUTRAL'}"

    layer_lines = []
    if fresh_filter.consensus:
        for ln, lr in fresh_filter.consensus.layer_results.items():
            icon = "🟢" if lr.hmm_direction > 0 else ("🔴" if lr.hmm_direction < 0 else "🟡")
            layer_lines.append(f"  {icon} {lr.label}: {lr.score:+.3f}")

    return f"""
🔍 VERIFY [{prop_id}]
{pair}  {_dir_icon(original_direction)}  —  {remaining_min}m {remaining_sec}s remaining

Price     : ${current_price:,.4f}  (was ${original_price:,.4f}  {drift_icon} {drift_str})

{signal_icon} {signal_verdict}
Consensus : {fresh_consensus:+.4f}  (was {original_consensus:+.4f},  delta {consensus_delta:+.4f})
{chr(10).join(layer_lines)}

{'/approve ' + prop_id + '  |  /reject ' + prop_id}
""".strip()


def verify_no_data(
    prop_id: str,
    pair: str,
    current_price: float,
    original_price: float,
    remaining_secs: int,
) -> str:
    drift_pct = (current_price - original_price) / original_price * 100 if original_price else 0
    remaining_min = remaining_secs // 60
    remaining_sec = remaining_secs % 60
    return (
        f"⚠️ VERIFY [{prop_id}] — {pair}\n"
        f"Could not fetch fresh HMM data. Price: ${current_price:,.4f} ({drift_pct:+.2f}% drift).\n"
        f"{remaining_min}m {remaining_sec}s remaining.\n"
        f"/approve {prop_id}  |  /reject {prop_id}"
    )


def daily_summary_message(summary_text: str, bank: float, daily_pnl: float) -> str:
    icon = "📈" if daily_pnl >= 0 else "📉"
    return f"""
{icon} DAILY SUMMARY
{_now()}

Bank: ${bank:,.2f}  |  Daily P&L: ${daily_pnl:+,.2f}

{summary_text}
""".strip()


def help_message() -> str:
    return """
🤖 HMM DAY TRADING BOT

Commands:
  /trades          — Open positions + unrealized P&L
  /status          — Account balance, mode, daily P&L
  /pending         — Pending trade proposals
  /approve <id>    — Approve a trade proposal
  /reject <id>     — Reject a trade proposal
  /verify <id>     — Re-check if a pending signal is still valid (no tokens)
  /exit <PAIR>     — Evaluate + execute exit (e.g. /exit BTC/USDT)
  /strategy <PAIR> — On-demand strategy eval (uses tokens)
  /evaluate on     — Enable FULL mode (evaluations + proposals)
  /evaluate off    — NOTIFY_ONLY mode (proposals only, no AI text)
  /debug on        — Print each pair's scan result to console
  /debug off       — Quiet console (logs still written to files)
  /scans on        — Send scan summary every 15 min
  /scans off       — Suppress scan summaries (trade proposals still sent)
  /shorts on       — Enable short selling (requires Kraken margin)
  /shorts off      — Disable shorts, LONG signals only
  /pause           — Halt new trade entries
  /resume          — Resume new trade entries
  /config          — Show current strategy config
  /review          — Trigger immediate strategy review
  /help            — This message
""".strip()


def config_message(params: dict) -> str:
    return f"""
⚙️ CURRENT STRATEGY CONFIG

Entry threshold : {params.get('entry_consensus_thresh', 0)}
Exit threshold  : {params.get('exit_consensus_thresh', 0)}
Min layers      : {params.get('min_layers_agree', 0)}/4

Stop loss       : {params.get('stop_loss_pct', 0)*100:.1f}%
Take profit     : {params.get('take_profit_pct', 0)*100:.1f}%
Trailing stop   : {params.get('trailing_stop_pct', 0)*100:.1f}%
Position size   : {params.get('position_size_pct', 0)*100:.0f}%
Max trades      : {params.get('max_concurrent_trades', 0)}
Backtest gate   : WR>{params.get('backtest_min_win_rate',0)*100:.0f}% PF>{params.get('backtest_min_profit_factor',0)} DD>{params.get('backtest_max_drawdown',0)}%
Short selling   : {'✅ enabled' if params.get('allow_shorts') else '❌ disabled (/shorts on to enable)'}

Last reviewed   : {params.get('last_reviewed') or 'Never'}
Review notes    : {params.get('review_notes') or 'None'}
""".strip()
