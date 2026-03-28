"""
state/state_manager.py — JSON-backed state persistence.

All reads/writes go through this module. State is stored in
data/state.json and is the single source of truth for open
positions, pending proposals, cooldowns, and mode settings.

Bank balance is always overwritten from the live Kraken balance
at the start of each scan cycle — never calculated manually.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import STATE_FILE


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict:
    if not STATE_FILE.exists():
        return _default_state()
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return _default_state()


def _save(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def _default_state() -> dict:
    from config import DEBUG as _DEBUG_DEFAULT, ALLOW_SHORTS as _ALLOW_SHORTS_DEFAULT
    return {
        "bank": 0.0,                  # Populated from live Kraken balance
        "free_capital": 0.0,          # bank minus capital locked in positions
        "mode": "FULL",               # "FULL" or "NOTIFY_ONLY"
        "debug": _DEBUG_DEFAULT,      # Toggleable via /debug on|off
        "allow_shorts": _ALLOW_SHORTS_DEFAULT,  # Toggleable via /shorts on|off
        "scan_notifications": True,             # Toggleable via /scans on|off
        "paused": False,
        "last_scan": None,
        "last_account_sync": None,
        "open_positions": [],
        "pending_proposals": [],
        "cooldowns": {},              # {pair: ISO timestamp of cooldown expiry}
        "daily_pnl": 0.0,
        "daily_loss_limit": -20.0,    # USD — halt if daily PnL drops below this
        "daily_trade_date": None,     # Tracks which UTC date daily_pnl covers
    }


# ============================================================
# Account / Bank
# ============================================================

def sync_account(usdt_balance: float, reserved_usdt: float = 0.0) -> None:
    """
    Called at the start of every scan cycle with live Kraken balances.
    Overwrites bank and free_capital — never trust cached values.
    """
    state = _load()
    state["bank"] = round(usdt_balance + reserved_usdt, 4)
    state["free_capital"] = round(usdt_balance, 4)
    state["last_account_sync"] = _now_iso()
    _save(state)


def get_bank() -> float:
    return _load().get("bank", 0.0)


def get_free_capital() -> float:
    return _load().get("free_capital", 0.0)


# ============================================================
# Mode
# ============================================================

def get_mode() -> str:
    return _load().get("mode", "FULL")


def set_mode(mode: str) -> None:
    assert mode in ("FULL", "NOTIFY_ONLY")
    state = _load()
    state["mode"] = mode
    _save(state)


def get_debug() -> bool:
    from config import DEBUG as _env_default
    return _load().get("debug", _env_default)


def set_debug(enabled: bool) -> None:
    state = _load()
    state["debug"] = enabled
    _save(state)


def get_scan_notifications() -> bool:
    """Whether to send the 15-minute scan summary to Telegram. Default on."""
    return _load().get("scan_notifications", True)


def set_scan_notifications(enabled: bool) -> None:
    state = _load()
    state["scan_notifications"] = enabled
    _save(state)


def get_allow_shorts() -> bool:
    from config import ALLOW_SHORTS as _default
    return _load().get("allow_shorts", _default)


def set_allow_shorts(enabled: bool) -> None:
    """
    Toggle short selling. Persists across restarts.
    Note: enabling this requires Kraken margin trading on your account.
    The signal_filter reads ALLOW_SHORTS from config — we patch it live here too.
    """
    import config as _cfg
    state = _load()
    state["allow_shorts"] = enabled
    _save(state)
    # Patch the live config so the running signal_filter picks it up immediately
    # without requiring a restart
    _cfg.ALLOW_SHORTS = enabled


def is_paused() -> bool:
    return _load().get("paused", False)


def set_paused(paused: bool) -> None:
    state = _load()
    state["paused"] = paused
    _save(state)


# ============================================================
# Open Positions
# ============================================================

def get_open_positions() -> list[dict]:
    return _load().get("open_positions", [])


def add_position(
    pair: str,
    direction: str,        # "LONG" or "SHORT"
    entry_price: float,
    size_usd: float,
    stop_loss: float,
    take_profit: float,
    kraken_order_id: str = "",
    leverage: float = 1.0,
    confidence: float = 0.0,
    consensus: float = 0.0,
) -> str:
    """Add a new open position. Returns the generated position ID."""
    pos_id = f"pos_{uuid.uuid4().hex[:8]}"
    position = {
        "id": pos_id,
        "pair": pair,
        "direction": direction,
        "entry_price": entry_price,
        "entry_time": _now_iso(),
        "size_usd": size_usd,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "trailing_stop_active": False,
        "highest_price": entry_price,
        "lowest_price": entry_price,
        "kraken_order_id": kraken_order_id,
        "leverage": leverage,
        "confidence": confidence,
        "consensus": consensus,
    }
    state = _load()
    state["open_positions"].append(position)
    _save(state)
    return pos_id


def remove_position(pos_id: str) -> Optional[dict]:
    """Remove a position by ID and return it (for trade logging)."""
    state = _load()
    positions = state["open_positions"]
    match = next((p for p in positions if p["id"] == pos_id), None)
    if match:
        state["open_positions"] = [p for p in positions if p["id"] != pos_id]
        _save(state)
    return match


def update_position(pos_id: str, **kwargs) -> None:
    """Patch specific fields on an open position."""
    state = _load()
    for pos in state["open_positions"]:
        if pos["id"] == pos_id:
            pos.update(kwargs)
            break
    _save(state)


def get_position_by_pair(pair: str) -> Optional[dict]:
    return next((p for p in get_open_positions() if p["pair"] == pair), None)


# ============================================================
# Pending Proposals
# ============================================================

def add_proposal(
    pair: str,
    direction: str,
    signal_snapshot: dict,
    approval_window_seconds: int = 300,
) -> str:
    """
    Store a pending trade proposal.
    Returns the proposal ID to embed in the Telegram message.
    """
    from datetime import timedelta
    prop_id = f"prop_{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc)
    proposal = {
        "id": prop_id,
        "pair": pair,
        "direction": direction,
        "proposed_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=approval_window_seconds)).isoformat(),
        "signal_snapshot": signal_snapshot,
        "status": "pending",   # "pending" | "approved" | "rejected" | "expired"
    }
    state = _load()
    state["pending_proposals"].append(proposal)
    _save(state)
    return prop_id


def get_pending_proposals() -> list[dict]:
    """Return only proposals that haven't expired yet."""
    now = datetime.now(timezone.utc)
    proposals = _load().get("pending_proposals", [])
    active = []
    for p in proposals:
        if p["status"] != "pending":
            continue
        expires = datetime.fromisoformat(p["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if now < expires:
            active.append(p)
    return active


def resolve_proposal(prop_id: str, status: str) -> Optional[dict]:
    """
    Mark a proposal as approved / rejected / expired.
    Returns the proposal dict if found.
    """
    assert status in ("approved", "rejected", "expired")
    state = _load()
    match = None
    for p in state["pending_proposals"]:
        if p["id"] == prop_id:
            p["status"] = status
            match = p
            break
    _save(state)
    return match


def expire_stale_proposals() -> list[str]:
    """Mark all timed-out pending proposals as expired. Returns expired IDs."""
    now = datetime.now(timezone.utc)
    state = _load()
    expired_ids = []
    for p in state["pending_proposals"]:
        if p["status"] != "pending":
            continue
        expires = datetime.fromisoformat(p["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if now >= expires:
            p["status"] = "expired"
            expired_ids.append(p["id"])
    _save(state)
    return expired_ids


# ============================================================
# Cooldowns
# ============================================================

def set_cooldown(pair: str, bars: int, bar_minutes: int = 15) -> None:
    """Set a cooldown for a pair after an exit."""
    from datetime import timedelta
    expiry = datetime.now(timezone.utc) + timedelta(minutes=bars * bar_minutes)
    state = _load()
    state["cooldowns"][pair] = expiry.isoformat()
    _save(state)


def is_in_cooldown(pair: str) -> bool:
    cooldowns = _load().get("cooldowns", {})
    expiry_str = cooldowns.get(pair)
    if not expiry_str:
        return False
    expiry = datetime.fromisoformat(expiry_str)
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < expiry


# ============================================================
# Daily P&L Tracking
# ============================================================

def update_daily_pnl(pnl_delta: float) -> float:
    """Add a trade P&L to the daily running total. Returns new total."""
    today = datetime.now(timezone.utc).date().isoformat()
    state = _load()

    # Reset if new day
    if state.get("daily_trade_date") != today:
        state["daily_pnl"] = 0.0
        state["daily_trade_date"] = today

    state["daily_pnl"] = round(state["daily_pnl"] + pnl_delta, 4)
    _save(state)
    return state["daily_pnl"]


def get_daily_pnl() -> float:
    return _load().get("daily_pnl", 0.0)


def is_daily_loss_limit_hit() -> bool:
    state = _load()
    return state.get("daily_pnl", 0.0) <= state.get("daily_loss_limit", -20.0)


# ============================================================
# Scan Timestamp
# ============================================================

def update_last_scan() -> None:
    state = _load()
    state["last_scan"] = _now_iso()
    _save(state)


def get_full_state() -> dict:
    """Return the full state dict (for /status command and Claude context)."""
    return _load()
