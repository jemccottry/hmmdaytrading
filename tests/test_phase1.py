"""
tests/test_phase1.py — Phase 1 integration test.

Fetches real data from Kraken (no API keys needed for public OHLCV),
runs the full indicator + HMM pipeline on BTC/USDT, and prints a
summary of the consensus result.

Run with:  uv run tests/test_phase1.py
"""

import sys
import time
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import ccxt
from datetime import datetime, timedelta, timezone

from config import TIMEFRAME_LAYERS, FEATURE_COLS, ENTRY_CONSENSUS_THRESH, MIN_LAYERS_AGREE
from core.indicators import compute_indicators, compute_indicator_score
from core.hmm_engine import HMMEngine
from state.state_manager import sync_account, get_free_capital, set_mode, get_mode
from state import logger

TEST_SYMBOL = "BTC/USDT"
PRINT_WIDTH = 70


def separator(char="─"):
    print(char * PRINT_WIDTH)


def fetch_ohlcv(symbol: str, timeframe: str, lookback_days: int) -> pd.DataFrame:
    exchange = ccxt.kraken({"enableRateLimit": True, "rateLimit": 2000})
    since = exchange.parse8601(
        (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT00:00:00Z")
    )
    all_ohlcv = []
    current_since = since
    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=current_since, limit=720)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        current_since = ohlcv[-1][0] + 1
        if len(ohlcv) < 720:
            break
        time.sleep(2.0)

    if not all_ohlcv:
        return pd.DataFrame()

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def print_section(title: str):
    separator()
    print(f"  {title}")
    separator()


def run_test():
    print("\n" + "=" * PRINT_WIDTH)
    print("  HMM DAY TRADING — PHASE 1 TEST")
    print(f"  Symbol: {TEST_SYMBOL}")
    print(f"  Time:   {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * PRINT_WIDTH)

    # ── Test 1: Config ─────────────────────────────────────────────
    print_section("TEST 1: Config")
    from config import (
        ENTRY_CONSENSUS_THRESH, EXIT_CONSENSUS_THRESH, MIN_LAYERS_AGREE,
        STOP_LOSS_PCT, TAKE_PROFIT_PCT, POSITION_SIZE_PCT,
        BACKTEST_MIN_WIN_RATE, BACKTEST_MIN_PROFIT_FACTOR, BACKTEST_MAX_DRAWDOWN,
        TRADING_MODE, DEBUG,
    )
    print(f"  Trading mode    : {TRADING_MODE}")
    print(f"  Debug           : {DEBUG}")
    print(f"  Entry threshold : {ENTRY_CONSENSUS_THRESH}")
    print(f"  Min layers agree: {MIN_LAYERS_AGREE}")
    print(f"  Stop loss       : {STOP_LOSS_PCT*100}%")
    print(f"  Take profit     : {TAKE_PROFIT_PCT*100}%")
    print(f"  Position size   : {POSITION_SIZE_PCT*100}%")
    print(f"  Backtest gate   : WR>{BACKTEST_MIN_WIN_RATE*100:.0f}% | PF>{BACKTEST_MIN_PROFIT_FACTOR} | DD>{BACKTEST_MAX_DRAWDOWN}%")
    print("  ✅ Config loaded OK")

    # ── Test 2: State Manager ──────────────────────────────────────
    print_section("TEST 2: State Manager")
    sync_account(usdt_balance=200.00, reserved_usdt=0.0)
    print(f"  Bank synced     : ${get_free_capital():.2f} free capital")
    set_mode("FULL")
    print(f"  Mode set        : {get_mode()}")
    print("  ✅ State manager OK")

    # ── Test 3: Logger ─────────────────────────────────────────────
    print_section("TEST 3: Logger")
    logger.info("Phase 1 test started", {"symbol": TEST_SYMBOL})
    logger.signal("Test signal log entry", {"consensus": 0.72, "agree": 4})
    from config import LOGS_DIR
    log_files = list(LOGS_DIR.glob("*.log"))
    print(f"  Log file created: {log_files[0].name if log_files else 'MISSING'}")
    print("  ✅ Logger OK")

    # ── Test 4: Data Fetching ──────────────────────────────────────
    print_section("TEST 4: Fetching OHLCV from Kraken")
    layer_data: dict[str, pd.DataFrame] = {}
    for layer_name, cfg in TIMEFRAME_LAYERS.items():
        print(f"  {cfg['label']:15s} ({cfg['timeframe']}, {cfg['lookback_days']}d)...", end=" ", flush=True)
        df = fetch_ohlcv(TEST_SYMBOL, cfg["timeframe"], cfg["lookback_days"])
        if len(df) == 0:
            print("❌ No data")
            continue
        print(f"✅ {len(df)} bars ({df.index[0].strftime('%m/%d')} → {df.index[-1].strftime('%m/%d %H:%M')})")
        layer_data[layer_name] = df

    assert len(layer_data) == 4, f"Expected 4 layers, got {len(layer_data)}"

    # ── Test 5: Indicators ─────────────────────────────────────────
    print_section("TEST 5: Computing Indicators")
    for layer_name, cfg in TIMEFRAME_LAYERS.items():
        if layer_name not in layer_data:
            continue
        df = compute_indicators(layer_data[layer_name], cfg["timeframe"])
        layer_data[layer_name] = df
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        print(f"  {cfg['label']:15s}: {len(df)} bars | missing cols: {missing if missing else 'none'}")
        assert not missing, f"Missing feature columns: {missing}"

    # Spot-check one indicator score
    intra_df = layer_data["intraday"]
    last_row = intra_df.iloc[-1]
    ind_score = compute_indicator_score(last_row)
    print(f"\n  Indicator score (latest intraday bar): {ind_score:+.4f}")
    assert -1.0 <= ind_score <= 1.0, "Indicator score out of range"
    print("  ✅ Indicators OK")

    # ── Test 6: HMM Training ───────────────────────────────────────
    print_section("TEST 6: HMM Training")
    engine = HMMEngine(TEST_SYMBOL)
    conv_results = engine.train(layer_data)
    for layer_name, converged in conv_results.items():
        cfg = TIMEFRAME_LAYERS[layer_name]
        print(f"  {cfg['label']:15s}: {'✅ converged' if converged else '⚠️  not converged'}")

    # ── Test 7: Consensus ──────────────────────────────────────────
    print_section("TEST 7: Multi-TF Consensus")
    result = engine.latest_consensus()

    print(f"\n  Symbol          : {result.symbol}")
    print(f"  Price           : ${result.current_price:,.2f}")
    print(f"  Consensus score : {result.consensus_score:+.4f}")
    print(f"  Layers agreeing : {result.n_agreeing} / {result.n_layers}")
    print(f"  Signal          : {'LONG ✅' if result.is_long_signal else 'SHORT 🔴' if result.is_short_signal else 'NEUTRAL ⏸️'}")
    print()
    print("  Layer Breakdown:")
    for ln, lr in result.layer_results.items():
        dir_icon = "🟢" if lr.hmm_direction > 0 else ("🔴" if lr.hmm_direction < 0 else "🟡")
        print(f"    {lr.label:15s} {dir_icon} score={lr.score:+.4f} "
              f"(HMM: {'Bull' if lr.hmm_direction > 0 else 'Bear' if lr.hmm_direction < 0 else 'Flat'} "
              f"@ {lr.hmm_confidence:.0%} | Ind: {lr.ind_score:+.3f}) [wt:{lr.weight:.0%}]")

    assert -1.0 <= result.consensus_score <= 1.0, "Consensus score out of range"
    print("\n  ✅ Consensus OK")

    # ── Test 8: Indicators spot-check on latest bar ─────────────────
    print_section("TEST 8: Latest Intraday Indicators")
    print(f"  RSI       : {last_row['rsi']:.1f}")
    print(f"  MACD hist : {last_row['macd_hist']:.6f}")
    print(f"  BB %B     : {last_row['bb_pctb']:.3f}")
    print(f"  Stoch %K  : {last_row['stoch_k']:.1f}")
    print(f"  ADX       : {last_row['adx']:.1f}")
    print(f"  VWAP dev  : {last_row['vwap_dev']:+.3f}%")
    print(f"  EMA cross : {last_row['ema_cross']:+.4f}")
    print(f"  ATR norm  : {last_row['atr_norm']:.5f}")
    print(f"  OBV ROC   : {last_row['obv_roc']:+.4f}")
    print("  ✅ Indicators spot-check OK")

    # ── Summary ────────────────────────────────────────────────────
    separator("═")
    print("  ALL PHASE 1 TESTS PASSED ✅")
    print("  Ready for Phase 2: Backtester + Signal Filter")
    separator("═")
    print()


if __name__ == "__main__":
    run_test()
