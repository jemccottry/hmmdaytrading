"""
state/logger.py — Daily rotating log files + monthly trade history.

All activity is written to data/logs/YYYY-MM-DD.log (plain text).
Completed trades are appended to data/logs/trades_YYYY-MM.json.
Strategy reviews are saved to data/logs/strategy_reviews/YYYY-MM-DD.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import LOGS_DIR, STRATEGY_REVIEWS_DIR


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _daily_log_path() -> Path:
    return LOGS_DIR / f"{_today()}.log"


def _trades_path() -> Path:
    return LOGS_DIR / f"trades_{_month()}.json"


# ============================================================
# Activity Log (plain text, daily rotation)
# ============================================================

def log(level: str, message: str, data: dict | None = None) -> None:
    """
    Append a line to today's activity log.

    level: "INFO" | "SIGNAL" | "TRADE" | "ERROR" | "WARN" | "REVIEW"
    """
    timestamp = _now_iso()
    line = f"[{timestamp}] [{level:6s}] {message}"
    if data:
        line += f" | {json.dumps(data, default=str)}"
    line += "\n"

    log_path = _daily_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(line)


def info(message: str, data: dict | None = None) -> None:
    log("INFO", message, data)


def signal(message: str, data: dict | None = None) -> None:
    log("SIGNAL", message, data)


def trade(message: str, data: dict | None = None) -> None:
    log("TRADE", message, data)


def warn(message: str, data: dict | None = None) -> None:
    log("WARN", message, data)


def error(message: str, data: dict | None = None) -> None:
    log("ERROR", message, data)


def review(message: str, data: dict | None = None) -> None:
    log("REVIEW", message, data)


# ============================================================
# Trade History (JSON, monthly files)
# ============================================================

def log_completed_trade(trade_record: dict) -> None:
    """
    Append a completed trade to the monthly trades JSON file.
    Creates the file if it doesn't exist.
    """
    path = _trades_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with open(path) as f:
            trades = json.load(f)
    else:
        trades = []

    trade_record["logged_at"] = _now_iso()
    trades.append(trade_record)

    with open(path, "w") as f:
        json.dump(trades, f, indent=2, default=str)


def get_trade_history(months: int = 2) -> list[dict]:
    """Load trade records from the last N calendar months."""
    from datetime import timedelta
    all_trades = []
    now = datetime.now(timezone.utc)
    for i in range(months):
        month_str = (now.replace(day=1) - timedelta(days=i * 30)).strftime("%Y-%m")
        path = LOGS_DIR / f"trades_{month_str}.json"
        if path.exists():
            with open(path) as f:
                all_trades.extend(json.load(f))
    return all_trades


# ============================================================
# Signal Scan Log (lightweight, one line per pair per scan)
# ============================================================

def log_scan_result(
    symbol: str,
    consensus: float,
    n_agreeing: int,
    passed_backtest: bool,
    signal_type: str | None,
) -> None:
    """
    Log the outcome of a single pair's scan cycle.
    Kept lightweight — no Claude context, no full state.
    """
    status = signal_type if signal_type else ("BT_PASS" if passed_backtest else "NO_SIGNAL")
    log("SIGNAL", f"{symbol:15s} consensus={consensus:+.4f} agree={n_agreeing}/4 → {status}")


# ============================================================
# Strategy Review Snapshots
# ============================================================

def save_strategy_review(review_data: dict) -> Path:
    """Save a weekly strategy review snapshot to its own dated JSON file."""
    path = STRATEGY_REVIEWS_DIR / f"{_today()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    review_data["saved_at"] = _now_iso()
    with open(path, "w") as f:
        json.dump(review_data, f, indent=2, default=str)
    return path


def get_latest_strategy_review() -> dict | None:
    """Load the most recent strategy review file, or None if none exist."""
    reviews = sorted(STRATEGY_REVIEWS_DIR.glob("*.json"), reverse=True)
    if not reviews:
        return None
    with open(reviews[0]) as f:
        return json.load(f)


# ============================================================
# Proposal Log
# ============================================================

def log_proposal(prop_id: str, pair: str, direction: str, status: str, details: dict | None = None) -> None:
    log("INFO", f"Proposal {prop_id} {pair} {direction} → {status}", details)
