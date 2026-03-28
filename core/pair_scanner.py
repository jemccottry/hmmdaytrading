"""
core/pair_scanner.py — Async parallel scanner for all USDT pairs.

Runs independently of the Telegram bot and trade execution.
Uses asyncio + semaphore to scan 30+ pairs concurrently without
hammering Kraken's rate limits.

Pipeline per pair (all pure Python, no tokens):
  1. Fetch OHLCV for all 4 timeframes
  2. Compute indicators
  3. Train HMM
  4. Compute consensus on all intraday bars
  5. Generate signals
  6. Run backtest
  7. Apply signal filter
  → If filter passes: add to signal queue for Claude evaluation
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import ccxt
import pandas as pd

from config import (
    TIMEFRAME_LAYERS, FEATURE_COLS, BACKTEST_DAYS,
    MAX_CONCURRENT_FETCHES, KRAKEN_RATE_LIMIT_MS, POSITION_SIZE_PCT,
)
from utils import dprint
from core.indicators import compute_indicators, compute_indicator_score
from core.hmm_engine import HMMEngine
from core.backtester import generate_signals, run_backtest
from core.signal_filter import apply_filter, FilterResult
from state import logger
from state.state_manager import (
    get_free_capital, get_open_positions, is_paused,
    is_in_cooldown, is_daily_loss_limit_hit,
)


# ============================================================
# OHLCV Fetching (sync — run in executor to not block event loop)
# ============================================================

def _fetch_ohlcv_sync(symbol: str, timeframe: str, lookback_days: int) -> pd.DataFrame:
    """Synchronous OHLCV fetch. Wrapped in asyncio executor for async use."""
    exchange = ccxt.kraken({"enableRateLimit": True, "rateLimit": KRAKEN_RATE_LIMIT_MS})
    since = exchange.parse8601(
        (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT00:00:00Z")
    )
    all_ohlcv = []
    current_since = since

    while True:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=current_since, limit=720)
        except ccxt.RateLimitExceeded:
            time.sleep(5)
            continue
        except Exception:
            break

        if not ohlcv:
            break

        all_ohlcv.extend(ohlcv)
        current_since = ohlcv[-1][0] + 1
        if len(ohlcv) < 720:
            break
        time.sleep(KRAKEN_RATE_LIMIT_MS / 1000)

    if not all_ohlcv:
        return pd.DataFrame()

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    return df[~df.index.duplicated(keep="first")].sort_index()


# ============================================================
# Per-pair scan
# ============================================================

async def scan_pair(
    symbol: str,
    semaphore: asyncio.Semaphore,
    loop: asyncio.AbstractEventLoop,
) -> Optional[FilterResult]:
    """
    Full pipeline for one pair. Returns a FilterResult if the signal
    passes all gates, None otherwise.
    """
    async with semaphore:
        try:
            dprint(f"→ {symbol}: fetching data")

            # ── 1. Fetch all timeframes ───────────────────────────
            layer_data: dict[str, pd.DataFrame] = {}
            for layer_name, cfg in TIMEFRAME_LAYERS.items():
                df = await loop.run_in_executor(
                    None,
                    _fetch_ohlcv_sync,
                    symbol,
                    cfg["timeframe"],
                    cfg["lookback_days"],
                )
                if len(df) < cfg["hmm_states"] * 10:
                    dprint(f"  {symbol}/{layer_name}: insufficient data ({len(df)} bars), skipping")
                    logger.info(f"{symbol}/{layer_name}: insufficient data ({len(df)} bars), skipping")
                    return None
                layer_data[layer_name] = df

            dprint(f"  {symbol}: data fetched, computing indicators")

            # ── 2. Compute indicators ─────────────────────────────
            for layer_name, cfg in TIMEFRAME_LAYERS.items():
                df = compute_indicators(layer_data[layer_name], cfg["timeframe"])
                if len(df) < cfg["hmm_states"] * 5:
                    return None
                layer_data[layer_name] = df

            dprint(f"  {symbol}: training HMM")

            # ── 3. Train HMM ──────────────────────────────────────
            engine = HMMEngine(symbol)
            try:
                engine.train(layer_data)
            except RuntimeError as exc:
                logger.warn(f"{symbol}: HMM training failed — {exc}")
                return None

            # ── 4. Consensus on all intraday bars ─────────────────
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

            intraday_layer = engine.get_intraday_df()
            if intraday_layer is not None:
                intraday_df["hmm_direction"] = intraday_layer["hmm_direction"].reindex(intraday_df.index)
                intraday_df["hmm_confidence"] = intraday_layer["hmm_confidence"].reindex(intraday_df.index)
                intraday_df.fillna({"hmm_direction": 0, "hmm_confidence": 0.5}, inplace=True)

            # ── 5. Generate signals ───────────────────────────────
            intraday_df = generate_signals(intraday_df)

            # ── 6. Backtest (on BACKTEST_DAYS window) ─────────────
            free_cap = get_free_capital() or 200.0
            cutoff = intraday_df.index[-1] - pd.Timedelta(days=BACKTEST_DAYS)
            bt_df = _build_backtest_df(engine, layer_data, cutoff)
            if bt_df is None or len(bt_df) < 10:
                bt_df = intraday_df

            bt_result = run_backtest(bt_df, symbol=symbol, initial_capital=free_cap)

            # ── 7. Signal filter ──────────────────────────────────
            latest_consensus = engine.latest_consensus()
            n_open = len(get_open_positions())

            filter_result = apply_filter(
                consensus=latest_consensus,
                backtest=bt_result,
                n_open_positions=n_open,
                free_capital=free_cap,
                position_size_pct=POSITION_SIZE_PCT,
                is_paused=is_paused(),
                in_cooldown=is_in_cooldown(symbol),
                daily_loss_hit=is_daily_loss_limit_hit(),
            )

            # Always print each pair result when debug is on
            verdict = f"✅ {filter_result.direction}" if filter_result.passed else f"⛔ [{filter_result.stage}]"
            dprint(
                f"  {symbol:14s} consensus={latest_consensus.consensus_score:+.4f} "
                f"agree={latest_consensus.n_agreeing}/4  "
                f"WR={bt_result.win_rate*100:.0f}% PF={bt_result.profit_factor:.1f}  "
                f"→ {verdict}"
            )

            logger.log_scan_result(
                symbol=symbol,
                consensus=latest_consensus.consensus_score,
                n_agreeing=latest_consensus.n_agreeing,
                passed_backtest=filter_result.stage not in ("consensus",),
                signal_type=filter_result.direction if filter_result.passed else None,
            )

            if filter_result.passed:
                filter_result._engine = engine          # type: ignore[attr-defined]
                filter_result._backtest = bt_result     # type: ignore[attr-defined]
                filter_result._intraday_df = intraday_df  # type: ignore[attr-defined]
                return filter_result

            return None

        except Exception as exc:
            logger.error(f"{symbol}: scan error — {exc}")
            dprint(f"  {symbol}: ERROR — {exc}")
            return None


def _build_backtest_df(
    engine: HMMEngine,
    layer_data: dict,
    cutoff: pd.Timestamp,
) -> Optional[pd.DataFrame]:
    """
    Build a longer backtest DataFrame by re-running consensus computation
    on the weekly (1h) layer which covers 5 days of data.
    Falls back to intraday if weekly is unavailable.
    """
    # Use the weekly (1h) timeframe for a longer backtest window
    weekly_df = layer_data.get("weekly")
    if weekly_df is None:
        return None

    df = weekly_df.copy()
    consensus_scores = []
    layer_agreements = []
    ind_scores = []

    for idx in range(len(df)):
        t = df.index[idx]
        result = engine.consensus(t)
        consensus_scores.append(result.consensus_score)
        layer_agreements.append(result.n_agreeing)
        ind_scores.append(compute_indicator_score(df.iloc[idx]))

    df["consensus"] = consensus_scores
    df["n_layers_agree"] = layer_agreements
    df["ind_score"] = ind_scores

    # Get HMM state from the weekly layer within the engine
    weekly_layer = engine._layer_data.get("weekly")
    if weekly_layer is not None:
        df["hmm_direction"] = weekly_layer["hmm_direction"].reindex(df.index)
        df["hmm_confidence"] = weekly_layer["hmm_confidence"].reindex(df.index)
        df.fillna({"hmm_direction": 0, "hmm_confidence": 0.5}, inplace=True)

    df = generate_signals(df)
    return df


# ============================================================
# Full scan cycle (entry point called by orchestrator)
# ============================================================

async def run_scan_cycle(pairs: list[str]) -> list[FilterResult]:
    """
    Scan all pairs in parallel and return a list of FilterResults
    that passed all gates (ready for Claude evaluation).

    Called every 15 minutes by the orchestrator.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_FETCHES)
    loop = asyncio.get_event_loop()

    logger.info(f"Scan cycle started: {len(pairs)} pairs")
    dprint(f"\n{'='*55}")
    dprint(f"SCAN CYCLE — {len(pairs)} pairs")
    dprint(f"{'='*55}")
    start = time.time()

    tasks = [scan_pair(symbol, semaphore, loop) for symbol in pairs]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    passing = []
    for r in results:
        if isinstance(r, FilterResult) and r is not None and r.passed:
            passing.append(r)
        elif isinstance(r, Exception):
            logger.error(f"Scan task exception: {r}")

    elapsed = time.time() - start
    logger.info(f"Scan cycle complete: {len(passing)} signals from {len(pairs)} pairs in {elapsed:.1f}s")
    dprint(f"{'='*55}")
    dprint(f"Done: {len(passing)} signals in {elapsed:.1f}s")
    dprint(f"{'='*55}\n")
    return passing
