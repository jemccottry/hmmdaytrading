"""
utils.py — Shared helpers.

dprint() is the debug print used throughout the codebase.
Checks state.json at call time so /debug on|off takes effect immediately
without a restart.
"""

from datetime import datetime, timezone


def dprint(msg: str, data: dict | None = None) -> None:
    """
    Print to console only when debug mode is on.
    Reads the live debug flag from state so Telegram toggle works instantly.
    """
    from state.state_manager import get_debug
    if not get_debug():
        return

    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if data:
        import json
        line += f"  {json.dumps(data, default=str)}"
    print(line)
