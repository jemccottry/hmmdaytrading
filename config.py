"""
config.py — Central configuration loader.

Loads static defaults, then merges config_overrides.json on top.
All other modules import from here — never hardcode values elsewhere.
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Paths
# ============================================================
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
STATE_FILE = DATA_DIR / "state.json"
CONFIG_OVERRIDES_FILE = DATA_DIR / "config_overrides.json"
STRATEGY_REVIEWS_DIR = DATA_DIR / "logs" / "strategy_reviews"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
STRATEGY_REVIEWS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Environment Variables
# ============================================================
KRAKEN_API_KEY = os.getenv("KRAKEN_API_KEY", "")
KRAKEN_API_SECRET = os.getenv("KRAKEN_API_SECRET", "")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-6")

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

DEBUG = os.getenv("DEBUG", "false").lower() == "true"
TRADING_MODE = os.getenv("TRADING_MODE", "paper")  # "paper" or "live"

# ============================================================
# Multi-Timeframe Layer Definitions (static — not overridable)
# ============================================================
TIMEFRAME_LAYERS = {
    "macro": {
        "timeframe": "1d",
        "lookback_days": 365,
        "hmm_states": 3,
        "weight": 0.15,
        "label": "1Y Macro",
        "recency_halflife": 90,
    },
    "monthly": {
        "timeframe": "4h",
        "lookback_days": 30,
        "hmm_states": 3,
        "weight": 0.20,
        "label": "1M Trend",
        "recency_halflife": 30,
    },
    "weekly": {
        "timeframe": "1h",
        "lookback_days": 5,
        "hmm_states": 3,
        "weight": 0.30,
        "label": "5D Momentum",
        "recency_halflife": 15,
    },
    "intraday": {
        "timeframe": "15m",
        "lookback_days": 2,
        "hmm_states": 4,
        "weight": 0.35,
        "label": "1D Intraday",
        "recency_halflife": 8,
    },
}

FEATURE_COLS = [
    "rsi", "macd_hist", "bb_pctb", "atr_norm", "obv_roc",
    "stoch_k", "adx", "vwap_dev", "ema_cross", "log_return",
]

# ============================================================
# Strategy Parameters (defaults — overridable via config_overrides.json)
# ============================================================
_STRATEGY_DEFAULTS = {
    # Entry / exit consensus thresholds
    "entry_consensus_thresh": 0.55,
    "exit_consensus_thresh": -0.20,
    "min_layers_agree": 3,

    # Risk parameters
    "stop_loss_pct": 0.012,       # 1.2%
    "take_profit_pct": 0.025,     # 2.5%
    "trailing_stop_pct": 0.008,   # 0.8%
    "trailing_activate_pct": 0.01, # Activate trailing after 1% gain

    # Position sizing
    "position_size_pct": 0.15,    # 15% of free capital per trade
    "max_concurrent_trades": 3,

    # Hold / cooldown
    "max_hold_bars": 48,          # Force exit after 48 x 15m = 12h
    "cooldown_bars": 4,           # 4 x 15m = 1h cooldown after exit

    # Leverage (conservative)
    "use_leverage": False,
    "max_leverage": 2.0,
    "leverage_confidence_thresh": 0.90,

    # Backtest quality gates (signals blocked if below these)
    "backtest_min_win_rate": 0.45,
    "backtest_min_profit_factor": 1.2,
    "backtest_max_drawdown": -15.0,  # % (negative = loss)
    "backtest_days": 30,

    # Strategy review schedule
    "review_interval_days": 7,    # Weekly by default

    # Short selling — requires Kraken margin trading enabled on your account.
    # Set to False for spot-only (USDT-only) accounts.
    "allow_shorts": False,
}


def _load_overrides() -> dict:
    """Load strategy overrides from JSON, return empty dict if file missing."""
    if not CONFIG_OVERRIDES_FILE.exists():
        return {}
    try:
        with open(CONFIG_OVERRIDES_FILE) as f:
            data = json.load(f)
        # Strip metadata keys before merging
        return {k: v for k, v in data.items() if not k.startswith("_") and k != "last_reviewed" and k != "review_notes"}
    except Exception:
        return {}


# Merge defaults with overrides — overrides win
_overrides = _load_overrides()
_strategy = {**_STRATEGY_DEFAULTS, **_overrides}

# Expose as module-level names for easy import
ENTRY_CONSENSUS_THRESH: float = _strategy["entry_consensus_thresh"]
EXIT_CONSENSUS_THRESH: float = _strategy["exit_consensus_thresh"]
MIN_LAYERS_AGREE: int = _strategy["min_layers_agree"]

STOP_LOSS_PCT: float = _strategy["stop_loss_pct"]
TAKE_PROFIT_PCT: float = _strategy["take_profit_pct"]
TRAILING_STOP_PCT: float = _strategy["trailing_stop_pct"]
TRAILING_ACTIVATE_PCT: float = _strategy["trailing_activate_pct"]

POSITION_SIZE_PCT: float = _strategy["position_size_pct"]
MAX_CONCURRENT_TRADES: int = _strategy["max_concurrent_trades"]

MAX_HOLD_BARS: int = _strategy["max_hold_bars"]
COOLDOWN_BARS: int = _strategy["cooldown_bars"]

USE_LEVERAGE: bool = _strategy["use_leverage"]
MAX_LEVERAGE: float = _strategy["max_leverage"]
LEVERAGE_CONFIDENCE_THRESH: float = _strategy["leverage_confidence_thresh"]

BACKTEST_MIN_WIN_RATE: float = _strategy["backtest_min_win_rate"]
BACKTEST_MIN_PROFIT_FACTOR: float = _strategy["backtest_min_profit_factor"]
BACKTEST_MAX_DRAWDOWN: float = _strategy["backtest_max_drawdown"]
BACKTEST_DAYS: int = _strategy["backtest_days"]

REVIEW_INTERVAL_DAYS: int = _strategy["review_interval_days"]
ALLOW_SHORTS: bool = _strategy["allow_shorts"]

# ============================================================
# Scanner Settings (not overridable via strategy review)
# ============================================================
SCAN_INTERVAL_MINUTES: int = 15       # Kept for reference — cron is source of truth
APPROVAL_WINDOW_SECONDS: int = 900    # 15 minutes — full scan period
MAX_CONCURRENT_FETCHES: int = 5       # Async semaphore for API calls
KRAKEN_RATE_LIMIT_MS: int = 2000      # Respect Kraken rate limits

# ============================================================
# Cron Schedules
# All times are Eastern (America/New_York) — DST handled automatically.
# CRON_TIMEZONE is passed to the APScheduler instance in orchestrator.py.
# ============================================================
CRON_TIMEZONE = "America/New_York"

# Pair scan — :00, :15, :30, :45 every hour (timezone-agnostic)
CRON_SCAN = {"minute": "0,15,30,45"}

# Position monitor — every minute (timezone-agnostic)
CRON_MONITOR = {"minute": "*"}

# Proposal expiry — every minute (timezone-agnostic)
CRON_EXPIRE = {"minute": "*"}

# Daily reset + summary — 10pm Eastern
CRON_DAILY = {"hour": "22", "minute": "0"}

# Pair list refresh — 6am Eastern daily
CRON_REFRESH_PAIRS = {"hour": "6", "minute": "0"}

# Weekly strategy review — Monday 8am Eastern
# Change day_of_week to "mon,thu" for twice-weekly, "*" for daily
CRON_WEEKLY_REVIEW = {"day_of_week": "mon", "hour": "8", "minute": "0"}

# ============================================================
# Utility
# ============================================================
def reload_overrides():
    """Call this to hot-reload strategy overrides without restarting."""
    global _overrides, _strategy
    global ENTRY_CONSENSUS_THRESH, EXIT_CONSENSUS_THRESH, MIN_LAYERS_AGREE
    global STOP_LOSS_PCT, TAKE_PROFIT_PCT, TRAILING_STOP_PCT, TRAILING_ACTIVATE_PCT
    global POSITION_SIZE_PCT, MAX_CONCURRENT_TRADES, MAX_HOLD_BARS, COOLDOWN_BARS
    global USE_LEVERAGE, MAX_LEVERAGE, LEVERAGE_CONFIDENCE_THRESH
    global BACKTEST_MIN_WIN_RATE, BACKTEST_MIN_PROFIT_FACTOR, BACKTEST_MAX_DRAWDOWN
    global BACKTEST_DAYS, REVIEW_INTERVAL_DAYS, ALLOW_SHORTS

    _overrides = _load_overrides()
    _strategy = {**_STRATEGY_DEFAULTS, **_overrides}

    ENTRY_CONSENSUS_THRESH = _strategy["entry_consensus_thresh"]
    EXIT_CONSENSUS_THRESH = _strategy["exit_consensus_thresh"]
    MIN_LAYERS_AGREE = _strategy["min_layers_agree"]
    STOP_LOSS_PCT = _strategy["stop_loss_pct"]
    TAKE_PROFIT_PCT = _strategy["take_profit_pct"]
    TRAILING_STOP_PCT = _strategy["trailing_stop_pct"]
    TRAILING_ACTIVATE_PCT = _strategy["trailing_activate_pct"]
    POSITION_SIZE_PCT = _strategy["position_size_pct"]
    MAX_CONCURRENT_TRADES = _strategy["max_concurrent_trades"]
    MAX_HOLD_BARS = _strategy["max_hold_bars"]
    COOLDOWN_BARS = _strategy["cooldown_bars"]
    USE_LEVERAGE = _strategy["use_leverage"]
    MAX_LEVERAGE = _strategy["max_leverage"]
    LEVERAGE_CONFIDENCE_THRESH = _strategy["leverage_confidence_thresh"]
    BACKTEST_MIN_WIN_RATE = _strategy["backtest_min_win_rate"]
    BACKTEST_MIN_PROFIT_FACTOR = _strategy["backtest_min_profit_factor"]
    BACKTEST_MAX_DRAWDOWN = _strategy["backtest_max_drawdown"]
    BACKTEST_DAYS = _strategy["backtest_days"]
    REVIEW_INTERVAL_DAYS = _strategy["review_interval_days"]
    ALLOW_SHORTS = _strategy["allow_shorts"]


def get_all_strategy_params() -> dict:
    """Return all current strategy params as a dict (for Claude context)."""
    params = dict(_strategy)
    # Merge in live-toggled values from state so /config always reflects reality
    try:
        from state.state_manager import get_allow_shorts
        params["allow_shorts"] = get_allow_shorts()
    except Exception:
        pass
    return params
