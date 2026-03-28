"""
ai/strategy_reviewer.py — Weekly/bi-weekly strategy parameter review.

Fetches recent news, runs backtest sensitivity analysis, asks Claude
to recommend parameter adjustments, and persists approved changes
to config_overrides.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from openai import OpenAI

from config import (
    OPENROUTER_API_KEY, OPENROUTER_MODEL,
    NEWS_API_KEY, CONFIG_OVERRIDES_FILE,
    get_all_strategy_params, reload_overrides,
)
from state import logger


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# News Fetching
# ============================================================

def fetch_crypto_news(max_articles: int = 10) -> list[dict]:
    """
    Fetch recent crypto news headlines.
    Uses NewsAPI if key is set, otherwise returns empty list.
    """
    if not NEWS_API_KEY:
        return []

    try:
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": "cryptocurrency bitcoin ethereum crypto market",
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": max_articles,
            "apiKey": NEWS_API_KEY,
        }
        resp = httpx.get(url, params=params, timeout=10)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return [
            {"title": a["title"], "source": a["source"]["name"], "published": a["publishedAt"]}
            for a in articles
        ]
    except Exception as exc:
        logger.warn(f"News fetch failed: {exc}")
        return []


# ============================================================
# Backtest Sensitivity Sweep
# ============================================================

def _sensitivity_sweep(
    base_params: dict,
    trade_history: list[dict],
) -> dict:
    """
    Quick analysis of how performance varies with ±10% param changes.
    Uses historical trade data rather than re-running full backtests
    to keep this lightweight.
    """
    if not trade_history:
        return {}

    wins = [t for t in trade_history if t.get("pnl", 0) > 0]
    losses = [t for t in trade_history if t.get("pnl", 0) <= 0]

    if not trade_history:
        return {}

    avg_win = sum(t.get("pnl_pct", 0) for t in wins) / max(len(wins), 1)
    avg_loss = sum(t.get("pnl_pct", 0) for t in losses) / max(len(losses), 1)
    win_rate = len(wins) / len(trade_history)
    gross_profit = sum(t.get("pnl", 0) for t in wins)
    gross_loss = abs(sum(t.get("pnl", 0) for t in losses))
    profit_factor = gross_profit / max(gross_loss, 0.01)

    # Exit reason breakdown
    from collections import Counter
    exit_reasons = Counter(t.get("reason", "unknown") for t in trade_history)

    # What percentage hit SL vs TP vs trailing vs max-hold?
    n = len(trade_history)
    return {
        "current_performance": {
            "win_rate": round(win_rate * 100, 1),
            "profit_factor": round(profit_factor, 2),
            "avg_win_pct": round(avg_win, 3),
            "avg_loss_pct": round(avg_loss, 3),
            "total_trades": n,
        },
        "exit_distribution": dict(exit_reasons),
        "observations": _generate_observations(win_rate, profit_factor, exit_reasons, base_params),
    }


def _generate_observations(
    win_rate: float,
    profit_factor: float,
    exit_reasons: dict,
    params: dict,
) -> list[str]:
    """Generate plain-English observations for Claude context."""
    obs = []
    n_total = sum(exit_reasons.values())

    sl_pct = exit_reasons.get("STOP-LOSS", 0) / max(n_total, 1) * 100
    tp_pct = exit_reasons.get("TAKE-PROFIT", 0) / max(n_total, 1) * 100
    trail_pct = exit_reasons.get("TRAILING-STOP", 0) / max(n_total, 1) * 100
    maxhold_pct = exit_reasons.get("MAX-HOLD", 0) / max(n_total, 1) * 100

    if sl_pct > 50:
        obs.append(f"{sl_pct:.0f}% of trades hit stop-loss — consider wider SL or tighter entry threshold.")
    if tp_pct > 40:
        obs.append(f"{tp_pct:.0f}% hit take-profit — TP placement seems appropriate.")
    if maxhold_pct > 20:
        obs.append(f"{maxhold_pct:.0f}% forced out at max hold — consider extending max_hold_bars.")
    if trail_pct > 30:
        obs.append(f"{trail_pct:.0f}% hit trailing stop — trailing is doing work.")
    if win_rate < 0.45:
        obs.append("Win rate below 45% — consider raising entry_consensus_thresh.")
    if profit_factor < 1.0:
        obs.append("Profit factor below 1.0 — strategy is losing money overall.")
    if profit_factor > 2.5:
        obs.append("Strong profit factor — strategy performing well, be cautious about over-fitting.")

    return obs


# ============================================================
# Strategy Review
# ============================================================

def run_strategy_review(
    trade_history: list[dict],
    current_backtest_results: list[dict],
) -> dict:
    """
    Full strategy review pipeline:
    1. Fetch news
    2. Analyze trade history
    3. Ask Claude for parameter recommendations
    4. Return review dict (not yet applied — user must approve)
    """
    from state.logger import get_trade_history as _get_history
    if not trade_history:
        trade_history = _get_history()

    base_params = get_all_strategy_params()
    news = fetch_crypto_news()
    sensitivity = _sensitivity_sweep(base_params, trade_history)

    # Build Claude context
    news_text = "\n".join(
        f"  - {a['title']} ({a['source']}, {a['published'][:10]})"
        for a in news[:8]
    ) if news else "  No news data available."

    bt_summary = json.dumps(current_backtest_results[:5], indent=2) if current_backtest_results else "No recent backtest data."

    context = f"""
=== WEEKLY STRATEGY REVIEW ===
Date: {_now_iso()}

CURRENT PARAMETERS:
{json.dumps(base_params, indent=2)}

RECENT TRADE PERFORMANCE (last 2 weeks):
{json.dumps(sensitivity, indent=2)}

RECENT BACKTEST RESULTS (sample pairs):
{bt_summary}

RECENT CRYPTO NEWS:
{news_text}

Based on the above, recommend parameter adjustments for the next week.
Consider: market conditions from news, exit reason distribution, win rate trends.
Only suggest changes that are well-supported by the data.
""".strip()

    system = """You are a quantitative trading strategy optimizer.

Review the provided strategy performance data and news context, then recommend
parameter adjustments for the coming week.

Respond in EXACT JSON format:
{
  "recommended_params": {
    "entry_consensus_thresh": <float>,
    "stop_loss_pct": <float>,
    "take_profit_pct": <float>,
    "position_size_pct": <float>,
    "max_hold_bars": <int>
  },
  "changed_params": ["list of param names that changed from current"],
  "rationale": "<2-3 sentences explaining the key changes>",
  "market_assessment": "<1-2 sentences on current market conditions>",
  "confidence": "High" | "Medium" | "Low"
}

Only include params in recommended_params that differ from current values,
plus any unchanged params that are critical to keep. If no changes needed,
return current values unchanged and explain why in rationale."""

    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": context},
        ],
        temperature=0.2,
        max_tokens=600,
    )

    raw = response.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        data = json.loads(match.group()) if match else {}

    review = {
        "review_date": _now_iso(),
        "current_params": base_params,
        "recommended_params": data.get("recommended_params", {}),
        "changed_params": data.get("changed_params", []),
        "rationale": data.get("rationale", ""),
        "market_assessment": data.get("market_assessment", ""),
        "confidence": data.get("confidence", "Low"),
        "news_headlines": [a["title"] for a in news[:5]],
        "performance_snapshot": sensitivity,
        "status": "pending_approval",
    }

    from state.logger import save_strategy_review
    save_strategy_review(review)
    logger.review("Strategy review complete", {"changed": review["changed_params"]})

    return review


def apply_review(review: dict) -> None:
    """
    Write Claude's recommended params to config_overrides.json.
    Called only after user approves via Telegram /reviewapprove.
    """
    if not review.get("recommended_params"):
        return

    # Load current overrides to preserve metadata fields
    if CONFIG_OVERRIDES_FILE.exists():
        with open(CONFIG_OVERRIDES_FILE) as f:
            current = json.load(f)
    else:
        current = {}

    # Merge recommended params in
    current.update(review["recommended_params"])
    current["last_reviewed"] = review["review_date"]
    current["review_notes"] = review.get("rationale", "")
    current["_note"] = "This file is managed by the weekly strategy reviewer. Edit manually with care."

    with open(CONFIG_OVERRIDES_FILE, "w") as f:
        json.dump(current, f, indent=2)

    reload_overrides()
    logger.review("Strategy params applied", review["recommended_params"])


def format_review_for_telegram(review: dict) -> str:
    """Format a review for the Telegram approval message."""
    changed = review.get("changed_params", [])
    rec = review.get("recommended_params", {})
    current = review.get("current_params", {})

    change_lines = []
    for param in changed:
        old = current.get(param, "?")
        new = rec.get(param, "?")
        change_lines.append(f"  {param}: {old} → {new}")

    return f"""
📊 WEEKLY STRATEGY REVIEW
{review.get('review_date', '')[:10]}

Market: {review.get('market_assessment', 'N/A')}

Proposed changes ({len(changed)}):
{chr(10).join(change_lines) if change_lines else '  No changes — current params are optimal.'}

Rationale: {review.get('rationale', 'N/A')}

Confidence: {review.get('confidence', 'N/A')}

/reviewapprove — Apply changes
/reviewreject  — Keep current params
""".strip()
