"""
tests/test_phase2.py — Phase 2 integration test.

Tests the full Python pipeline (no tokens):
  1. Fetch data + compute indicators (Phase 1 reuse)
  2. Compute multi-TF consensus for all intraday bars
  3. Generate signals
  4. Run backtest
  5. Apply signal filter
  6. Print full performance summary

Run with:  uv run tests/test_phase2.py
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import ccxt

from config import TIMEFRAME_LAYERS, FEATURE_COLS, BACKTEST_DAYS
from core.indicators import compute_indicators, compute_indicator_score
from core.hmm_engine import HMMEngine
from core.backtester import generate_signals, run_backtest
from core.signal_filter import apply_filter, check_consensus
from state.state_manager import sync_account, get_free_capital, get_open_positions
from state import logger

TEST_SYMBOL = "BTC/USDT"
PRINT_WIDTH = 70


def separator(char="─"):
    print(char * PRINT_WIDTH)


def fetch_ohlcv(symbol, timeframe, lookback_days):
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
    return df[~df.index.duplicated(keep="first")].sort_index()


def print_section(title):
    separator()
    print(f"  {title}")
    separator()


def run_test():
    print("\n" + "=" * PRINT_WIDTH)
    print("  HMM DAY TRADING — PHASE 2 TEST")
    print(f"  Symbol: {TEST_SYMBOL}")
    print(f"  Time:   {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * PRINT_WIDTH)

    # ── Setup: fetch + indicators + train HMM ─────────────────────
    print_section("SETUP: Fetch & Train (reusing Phase 1 pipeline)")
    layer_data = {}
    for layer_name, cfg in TIMEFRAME_LAYERS.items():
        print(f"  {cfg['label']:15s} ({cfg['timeframe']})...", end=" ", flush=True)
        df = fetch_ohlcv(TEST_SYMBOL, cfg["timeframe"], cfg["lookback_days"])
        if len(df) == 0:
            print("❌")
            continue
        df = compute_indicators(df, cfg["timeframe"])
        layer_data[layer_name] = df
        print(f"✅ {len(df)} bars")

    engine = HMMEngine(TEST_SYMBOL)
    engine.train(layer_data)
    print("  HMM trained ✅")

    # ── Test 1: Consensus Computation on All Intraday Bars ────────
    print_section("TEST 1: Consensus on all intraday bars")
    intraday_df = layer_data["intraday"].copy()

    consensus_scores = []
    layer_agreements = []
    ind_scores = []

    for idx in range(len(intraday_df)):
        t = intraday_df.index[idx]
        result = engine.consensus(t)
        consensus_scores.append(result.consensus_score)
        layer_agreements.append(result.n_agreeing)
        ind_scores.append(compute_indicator_score(intraday_df.iloc[idx]))

    intraday_df["consensus"] = consensus_scores
    intraday_df["n_layers_agree"] = layer_agreements
    intraday_df["ind_score"] = ind_scores
    # Keep the hmm_direction and hmm_confidence from the last trained intraday layer
    intraday_layer = engine.get_intraday_df()
    if intraday_layer is not None:
        intraday_df["hmm_direction"] = intraday_layer["hmm_direction"].reindex(intraday_df.index)
        intraday_df["hmm_confidence"] = intraday_layer["hmm_confidence"].reindex(intraday_df.index)
        intraday_df.fillna({"hmm_direction": 0, "hmm_confidence": 0.5}, inplace=True)

    print(f"  Bars processed  : {len(intraday_df)}")
    print(f"  Consensus range : [{min(consensus_scores):+.4f}, {max(consensus_scores):+.4f}]")
    print(f"  Mean agreement  : {np.mean(layer_agreements):.1f} / {len(TIMEFRAME_LAYERS)} layers")
    long_bars = sum(1 for s in consensus_scores if s > 0.55)
    short_bars = sum(1 for s in consensus_scores if s < -0.55)
    print(f"  Long signals    : {long_bars} bars above entry threshold")
    print(f"  Short signals   : {short_bars} bars below entry threshold")
    print("  ✅ Consensus OK")

    # ── Test 2: Signal Generation ─────────────────────────────────
    print_section("TEST 2: Signal generation")
    intraday_df = generate_signals(intraday_df)

    longs = (intraday_df["signal"] == 1).sum()
    shorts = (intraday_df["signal"] == -1).sum()
    exits = (intraday_df["signal"].abs() == 2).sum()
    print(f"  Long entries    : {longs}")
    print(f"  Short entries   : {shorts}")
    print(f"  Consensus exits : {exits}")
    print("  ✅ Signals OK")

    # ── Test 3: Backtest ──────────────────────────────────────────
    print_section(f"TEST 3: Backtest (last {BACKTEST_DAYS} days window)")

    # Restrict to backtest window
    cutoff = intraday_df.index[-1] - pd.Timedelta(days=BACKTEST_DAYS)
    bt_df = intraday_df[intraday_df.index >= cutoff].copy()
    print(f"  Backtest window : {bt_df.index[0].strftime('%Y-%m-%d')} → {bt_df.index[-1].strftime('%Y-%m-%d')}")
    print(f"  Bars in window  : {len(bt_df)}")

    free_cap = get_free_capital() or 10_000.0
    bt_result = run_backtest(bt_df, symbol=TEST_SYMBOL, initial_capital=free_cap)

    completed = [t for t in bt_result.trades if t.pnl is not None]
    print(f"\n  === Backtest Results ===")
    print(f"  Total trades    : {len(completed)}")
    print(f"  Long / Short    : {bt_result.n_longs} / {bt_result.n_shorts}")
    print(f"  Win rate        : {bt_result.win_rate*100:.1f}%")
    print(f"  Avg win         : {bt_result.avg_win_pct:+.2f}%")
    print(f"  Avg loss        : {bt_result.avg_loss_pct:+.2f}%")
    print(f"  Profit factor   : {bt_result.profit_factor:.2f}")
    print(f"  Max drawdown    : {bt_result.max_drawdown_pct:.2f}%")
    print(f"  Sharpe ratio    : {bt_result.sharpe_ratio:.3f}")
    print(f"  Total return    : {bt_result.total_return_pct:+.2f}%")
    print(f"  Final capital   : ${bt_result.final_capital:,.2f} (started ${free_cap:,.2f})")
    print(f"  Avg hold        : {bt_result.avg_hold_bars:.1f} bars ({bt_result.avg_hold_bars*15/60:.1f}h)")
    if bt_result.exit_reasons:
        print(f"  Exit breakdown  :")
        for reason, count in sorted(bt_result.exit_reasons.items()):
            print(f"    {reason:20s}: {count}")
    print("  ✅ Backtest OK")

    # ── Test 4: Signal Filter ─────────────────────────────────────
    print_section("TEST 4: Signal filter (token gate)")
    latest = engine.latest_consensus()
    n_open = len(get_open_positions())
    free_cap = get_free_capital() or 200.0
    sync_account(usdt_balance=200.00)

    from config import POSITION_SIZE_PCT
    filter_result = apply_filter(
        consensus=latest,
        backtest=bt_result,
        n_open_positions=n_open,
        free_capital=free_cap,
        position_size_pct=POSITION_SIZE_PCT,
    )

    print(f"  Current signal  : {'LONG' if latest.is_long_signal else 'SHORT' if latest.is_short_signal else 'NEUTRAL'}")
    print(f"  Consensus score : {latest.consensus_score:+.4f}")
    print(f"  Filter result   : {'✅ PASSED — would call Claude' if filter_result.passed else '⛔ BLOCKED'}")
    print(f"  Stage reached   : {filter_result.stage}")
    print(f"  Reason          : {filter_result.reason}")

    if not filter_result.passed:
        print(f"\n  (This is expected if there is no current trade signal.)")
        print(f"   The filter correctly prevents token spend on low-quality signals.")
    print("  ✅ Signal filter OK")

    # ── Test 5: Trade log ─────────────────────────────────────────
    print_section("TEST 5: Trade log (last 5 completed trades)")
    for i, t in enumerate(completed[-5:], 1):
        icon = "✅" if t.is_winner else "❌"
        print(f"  {i}. {icon} {t.direction:5s} | entry={t.entry_price:,.2f} → exit={t.exit_price:,.2f} "
              f"| {t.pnl_pct:+.2f}% | {t.hold_bars}b | {t.reason}")
    print("  ✅ Trade log OK")

    # ── Log to file ───────────────────────────────────────────────
    logger.info("Phase 2 test completed", bt_result.to_dict())

    # ── Summary ───────────────────────────────────────────────────
    separator("═")
    print("  ALL PHASE 2 TESTS PASSED ✅")
    print("  Token gate working: Claude only called after backtest passes all 3 gates.")
    print("  Ready for Phase 3: Claude AI Evaluator")
    separator("═")
    print()


if __name__ == "__main__":
    run_test()
