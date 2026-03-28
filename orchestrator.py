"""
orchestrator.py — Main coordination loop.

Ties together:
  - Kraken live account sync
  - Pair scanner (async, all USDT pairs)
  - Claude evaluator (tokens only after filter passes)
  - Trade execution
  - Telegram notifications
  - Position management (SL/TP/trailing/max-hold monitoring)
  - Weekly strategy review scheduling
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from telegram.ext import Application

from config import (
    APPROVAL_WINDOW_SECONDS, STOP_LOSS_PCT, TAKE_PROFIT_PCT, MAX_HOLD_BARS,
    REVIEW_INTERVAL_DAYS, TRADING_MODE, get_all_strategy_params,
    CRON_SCAN, CRON_MONITOR, CRON_EXPIRE,
    CRON_DAILY, CRON_REFRESH_PAIRS, CRON_WEEKLY_REVIEW, CRON_TIMEZONE,
)
from trading.kraken_client import (
    fetch_account_balance, fetch_usdt_pairs, place_market_order,
    close_position as kraken_close, get_current_price,
)
from trading.risk_manager import compute_trade_size, can_open_trade, compute_unrealized_pnl
from core.pair_scanner import run_scan_cycle
from core.signal_filter import FilterResult
from ai.evaluator import evaluate_trade, evaluate_exit, build_daily_summary
from ai.strategy_reviewer import run_strategy_review, apply_review, format_review_for_telegram
from bot.telegram_bot import send_message, build_application
from bot import formatters
from state import logger
from utils import dprint
from state.state_manager import (
    sync_account, get_bank, get_free_capital, get_open_positions,
    add_position, remove_position, update_position,
    add_proposal, get_pending_proposals, resolve_proposal, expire_stale_proposals,
    set_cooldown, is_in_cooldown, update_daily_pnl, get_daily_pnl,
    update_last_scan, get_mode, get_full_state, is_paused, get_debug,
    get_scan_notifications,
)


class Orchestrator:
    def __init__(self):
        self.approval_queue: asyncio.Queue = asyncio.Queue()
        self.exit_queue: asyncio.Queue = asyncio.Queue()
        self.strategy_queue: asyncio.Queue = asyncio.Queue()
        self.review_queue: asyncio.Queue = asyncio.Queue()
        self.verify_queue: asyncio.Queue = asyncio.Queue()
        self.pending_review: Optional[dict] = None

        self.usdt_pairs: list[str] = []
        self._scan_count_today = 0
        self._signals_today = 0
        self._daily_summary_sent = False
        self._app: Optional[Application] = None

    # ============================================================
    # Startup
    # ============================================================

    async def start(self) -> None:
        logger.info("Orchestrator starting")

        # Discover all USDT pairs once at startup (refreshed daily)
        self.usdt_pairs = fetch_usdt_pairs()
        logger.info(f"Loaded {len(self.usdt_pairs)} USDT pairs")

        # Initial account sync
        await self._sync_account()

        # Build Telegram app
        self._app = build_application(
            self.approval_queue,
            self.exit_queue,
            self.strategy_queue,
            self.review_queue,
            self.verify_queue,
        )

        # Schedule recurring jobs
        scheduler = AsyncIOScheduler(timezone=CRON_TIMEZONE)
        scheduler.add_job(self._scan_cycle,         "cron", id="scan",          **CRON_SCAN)
        scheduler.add_job(self._position_monitor,   "cron", id="monitor",       **CRON_MONITOR)
        scheduler.add_job(self._expire_proposals,   "cron", id="expire",        **CRON_EXPIRE)
        scheduler.add_job(self._daily_reset,        "cron", id="daily_reset",   **CRON_DAILY)
        scheduler.add_job(self._refresh_pairs,      "cron", id="refresh_pairs", **CRON_REFRESH_PAIRS)
        scheduler.add_job(self._weekly_review_check,"cron", id="weekly_review", **CRON_WEEKLY_REVIEW)
        scheduler.start()

        logger.info("Orchestrator started, beginning Telegram polling")

        # Run bot polling + command queue processor concurrently
        async with self._app:
            await self._app.initialize()
            await self._app.start()
            await self._app.updater.start_polling(drop_pending_updates=True)

            # Notify startup
            await send_message(
                self._app.bot,
                f"🟢 HMM Trading System started\n"
                f"Mode: {get_mode()} | Pairs: {len(self.usdt_pairs)} | "
                f"Capital: ${get_free_capital():,.2f}\n"
                f"{'[PAPER MODE]' if TRADING_MODE == 'paper' else '[LIVE MODE]'}",
            )

            # Main loop — process command queues
            await self._run_command_loop()

    # ============================================================
    # Account Sync
    # ============================================================

    async def _sync_account(self) -> None:
        """Fetch live Kraken balance and update state."""
        balance = fetch_account_balance()
        sync_account(
            usdt_balance=balance.usdt_free,
            reserved_usdt=balance.usdt_reserved,
        )
        logger.info(f"Account synced: ${balance.usdt_free:.2f} free, ${balance.usdt_total:.2f} total")

    # ============================================================
    # Scan Cycle (every 15 minutes)
    # ============================================================

    async def _scan_cycle(self) -> None:
        """Full scan: sync account → scan all pairs → evaluate signals → propose trades."""
        try:
            logger.info(f"=== Scan cycle {self._scan_count_today + 1} ===")
            dprint(f"\nScan cycle {self._scan_count_today + 1} | debug={get_debug()} | mode={get_mode()}")

            # Always sync account first so capital numbers are live
            await self._sync_account()
            dprint(f"Account: ${get_free_capital():,.2f} free | ${get_bank():,.2f} total")

            # Run parallel pair scanner
            passing_signals: list[FilterResult] = await run_scan_cycle(self.usdt_pairs)

            self._scan_count_today += 1
            update_last_scan()

            # Send scan summary only in FULL mode AND when scan notifications are on
            if get_mode() == "FULL" and get_scan_notifications() and self._app:
                top = [
                    {"symbol": s, "consensus": s, "n_agreeing": 0}
                    for s in self.usdt_pairs[:5]
                ]
                # Build a lightweight top-results list from passing signals
                top_results = []
                for fr in passing_signals[:5]:
                    top_results.append({
                        "symbol": fr.symbol,
                        "consensus": fr.consensus.consensus_score if fr.consensus else 0,
                        "n_agreeing": fr.consensus.n_agreeing if fr.consensus else 0,
                    })

                await send_message(
                    self._app.bot,
                    formatters.scan_summary(
                        n_pairs=len(self.usdt_pairs),
                        n_signals=len(passing_signals),
                        top_results=top_results,
                    ),
                )

            # Process each passing signal
            if passing_signals:
                dprint(f"{len(passing_signals)} signal(s) passed — calling Claude evaluator")
            for signal in passing_signals:
                await self._handle_signal(signal)

        except Exception as exc:
            logger.error(f"Scan cycle error: {exc}")
            if self._app:
                await send_message(self._app.bot, f"⚠️ Scan error: {exc}")

    # ============================================================
    # Signal Handling
    # ============================================================

    async def _handle_signal(self, filter_result: FilterResult) -> None:
        """Process a signal that passed all Python gates."""
        symbol = filter_result.symbol
        direction = filter_result.direction
        consensus = filter_result.consensus
        backtest = filter_result.backtest
        mode = get_mode()

        self._signals_today += 1

        if mode == "NOTIFY_ONLY":
            # Skip Claude — send proposal directly with Python-only data
            prop_id = add_proposal(
                pair=symbol,
                direction=direction,
                signal_snapshot={"consensus": consensus.consensus_score if consensus else 0},
                approval_window_seconds=APPROVAL_WINDOW_SECONDS,
            )
            if self._app:
                msg = (
                    f"⚡ SIGNAL [{prop_id}]: {symbol} {direction}\n"
                    f"Consensus: {consensus.consensus_score:+.4f} | "
                    f"Layers: {consensus.n_agreeing}/{consensus.n_layers}\n"
                    f"/approve {prop_id}  |  /reject {prop_id}"
                )
                await send_message(self._app.bot, msg)
            return

        # FULL mode: call Claude evaluator
        try:
            bank = get_bank()
            free_cap = get_free_capital()
            open_positions = get_open_positions()
            daily_pnl = get_daily_pnl()
            params = get_all_strategy_params()

            evaluation = evaluate_trade(
                symbol=symbol,
                direction=direction,
                consensus=consensus,
                backtest=backtest,
                bank=bank,
                free_capital=free_cap,
                open_positions=open_positions,
                daily_pnl=daily_pnl,
                strategy_params=params,
            )

            # Skip if Claude says no
            if evaluation.recommendation in ("SKIP", "HOLD"):
                logger.info(f"{symbol}: Claude says {evaluation.recommendation} — {evaluation.rationale}")
                if self._app:
                    await send_message(
                        self._app.bot,
                        f"ℹ️ {symbol} signal filtered by Claude: "
                        f"{evaluation.recommendation}\n{evaluation.rationale}",
                    )
                return

            # Compute final trade size with hard risk limits
            entry_price = consensus.current_price if consensus else 0
            hmm_conf = consensus.layer_results.get("intraday", None)
            hmm_confidence = hmm_conf.hmm_confidence if hmm_conf else 0.5

            sized = compute_trade_size(
                evaluation=evaluation,
                free_capital=free_cap,
                bank=bank,
                open_positions=open_positions,
                entry_price=entry_price,
                hmm_confidence=hmm_confidence,
            )

            if sized.size_usd <= 0:
                logger.info(f"{symbol}: zero size after risk adjustment, skipping")
                return

            # Store proposal and send to Telegram
            prop_id = add_proposal(
                pair=symbol,
                direction=direction,
                signal_snapshot={
                    "consensus": consensus.consensus_score if consensus else 0,
                    "entry_price": entry_price,
                    "size_usd": sized.size_usd,
                    "stop_loss": sized.stop_loss_price,
                    "take_profit": sized.take_profit_price,
                    "evaluation": evaluation.recommendation,
                },
                approval_window_seconds=APPROVAL_WINDOW_SECONDS,
            )

            if self._app:
                msg = formatters.trade_proposal(
                    filter_result=filter_result,
                    evaluation=evaluation,
                    sized=sized,
                    prop_id=prop_id,
                )
                await send_message(self._app.bot, msg)

        except Exception as exc:
            logger.error(f"{symbol}: signal handling error — {exc}")

    # ============================================================
    # Command Queue Processor
    # ============================================================

    async def _run_command_loop(self) -> None:
        """Process approval/exit/strategy/review commands from Telegram handlers."""
        while True:
            await asyncio.sleep(0.5)

            # Process approvals
            while not self.approval_queue.empty():
                action, prop_id = await self.approval_queue.get()
                if action == "approve":
                    await self._execute_approved_trade(prop_id)

            # Process exit requests
            while not self.exit_queue.empty():
                action, pair = await self.exit_queue.get()
                if action == "exit":
                    await self._execute_exit_request(pair)

            # Process on-demand strategy evaluations
            while not self.strategy_queue.empty():
                action, pair = await self.strategy_queue.get()
                if action == "strategy":
                    await self._run_on_demand_strategy(pair)

            # Process verify requests
            while not self.verify_queue.empty():
                action, prop_id = await self.verify_queue.get()
                if action == "verify":
                    await self._run_verify(prop_id)

            # Process review requests
            while not self.review_queue.empty():
                action, _ = await self.review_queue.get()
                if action == "review":
                    await self._run_strategy_review()
                elif action == "reviewapprove" and self.pending_review:
                    apply_review(self.pending_review)
                    self.pending_review = None
                    if self._app:
                        await send_message(self._app.bot, "✅ Strategy params updated.")
                elif action == "reviewreject":
                    self.pending_review = None
                    if self._app:
                        await send_message(self._app.bot, "Strategy review rejected. Keeping current params.")

    # ============================================================
    # Trade Execution
    # ============================================================

    async def _execute_approved_trade(self, prop_id: str) -> None:
        """Execute a trade after user approval, with final signal freshness check."""
        from state.state_manager import expire_stale_proposals
        expire_stale_proposals()

        proposal = resolve_proposal(prop_id, "approved")
        if not proposal:
            if self._app:
                await send_message(self._app.bot, f"Proposal {prop_id} not found or already expired.")
            return

        snap = proposal.get("signal_snapshot", {})
        symbol = proposal["pair"]
        direction = proposal["direction"]
        entry_price = snap.get("entry_price", 0)
        size_usd = snap.get("size_usd", 0)
        sl = snap.get("stop_loss", 0)
        tp = snap.get("take_profit", 0)

        if not entry_price or not size_usd:
            if self._app:
                await send_message(self._app.bot, f"Invalid proposal data for {prop_id}.")
            return

        # Verify current price hasn't moved too far from proposal price
        current_price = get_current_price(symbol) or entry_price
        slippage = abs(current_price - entry_price) / entry_price
        if slippage > 0.005:  # 0.5% price movement since proposal
            if self._app:
                await send_message(
                    self._app.bot,
                    f"⚠️ {symbol} price moved {slippage*100:.2f}% since proposal. "
                    f"Entry was ${entry_price:,.2f}, now ${current_price:,.2f}. Trade cancelled.",
                )
            return

        # Place order
        side = "buy" if direction == "LONG" else "sell"
        order = place_market_order(symbol, side, size_usd, current_price)

        if not order.success:
            if self._app:
                await send_message(self._app.bot, f"❌ Order failed for {symbol}: {order.error}")
            return

        # Record in state
        pos_id = add_position(
            pair=symbol,
            direction=direction,
            entry_price=order.price,
            size_usd=order.cost,
            stop_loss=sl,
            take_profit=tp,
            kraken_order_id=order.order_id,
        )

        # Notify
        if self._app:
            from trading.risk_manager import SizedTrade
            sized = SizedTrade(
                symbol=symbol, direction=direction,
                size_usd=order.cost, size_pct=0,
                entry_price=order.price,
                stop_loss_price=sl, take_profit_price=tp,
                leverage=1.0, claude_suggested_pct=0, claude_adjusted=False,
            )
            await send_message(
                self._app.bot,
                formatters.trade_opened(sized, order.order_id, order.paper),
            )

        logger.trade(
            f"Position opened: {symbol} {direction} ${order.cost:.2f} @ ${order.price:,.2f}",
            {"pos_id": pos_id, "order_id": order.order_id},
        )

    async def _execute_exit_request(self, pair: str) -> None:
        """Handle /exit command — evaluate with Claude then execute if approved."""
        positions = get_open_positions()
        position = next((p for p in positions if p["pair"] == pair), None)

        if not position:
            if self._app:
                await send_message(self._app.bot, f"No open position for {pair}.")
            return

        current_price = get_current_price(pair) or position["entry_price"]

        evaluation = evaluate_exit(
            symbol=pair,
            position=position,
            current_price=current_price,
            consensus_score=0,
            bank=get_bank(),
            daily_pnl=get_daily_pnl(),
        )

        if evaluation.recommendation == "EXIT_NOW":
            await self._close_position(position, current_price, "USER-EXIT")
        else:
            if self._app:
                await send_message(
                    self._app.bot,
                    f"🤔 Claude recommends HOLD for {pair}:\n{evaluation.rationale}\n\n"
                    f"To force exit anyway: /exit {pair} force",
                )

    async def _close_position(self, position: dict, exit_price: float, reason: str) -> None:
        """Close a position and record the result."""
        symbol = position["pair"]
        direction = position["direction"]
        size_usd = position.get("size_usd", 0)
        entry_price = position.get("entry_price", exit_price)
        amount = size_usd / entry_price if entry_price > 0 else 0

        order = kraken_close(symbol, direction, amount, exit_price)

        if not order.success and TRADING_MODE != "paper":
            if self._app:
                await send_message(self._app.bot, f"❌ Close order failed for {symbol}: {order.error}")
            return

        actual_exit = order.price if order.success else exit_price
        pnl_pct = (
            (actual_exit - entry_price) / entry_price * 100
            if direction == "LONG"
            else (entry_price - actual_exit) / entry_price * 100
        )
        pnl_usd = pnl_pct / 100 * size_usd

        # Remove from state and record daily P&L
        remove_position(position["id"])
        set_cooldown(symbol, bars=4)
        update_daily_pnl(pnl_usd)

        # Log trade
        trade_record = {
            **position,
            "exit_price": actual_exit,
            "exit_time": datetime.now(timezone.utc).isoformat(),
            "pnl": pnl_usd,
            "pnl_pct": pnl_pct,
            "reason": reason,
        }
        from state.logger import log_completed_trade
        log_completed_trade(trade_record)

        # Notify
        if self._app:
            await send_message(
                self._app.bot,
                formatters.trade_closed(position, actual_exit, pnl_usd, pnl_pct, reason, order.paper),
            )

        logger.trade(
            f"Position closed: {symbol} {direction} {pnl_pct:+.2f}% ${pnl_usd:+.2f} ({reason})"
        )

    # ============================================================
    # Position Monitor (every 1 minute)
    # ============================================================

    async def _position_monitor(self) -> None:
        """Check all open positions for SL/TP/trailing/max-hold hits."""
        from trading.risk_manager import check_sl_tp, should_trail_stop
        from config import MAX_HOLD_BARS

        positions = get_open_positions()
        if not positions:
            return

        for position in positions:
            pair = position["pair"]
            current_price = get_current_price(pair)
            if not current_price:
                continue

            entry_price = position.get("entry_price", current_price)
            direction = position.get("direction", "LONG")
            entry_time = datetime.fromisoformat(position["entry_time"])
            if entry_time.tzinfo is None:
                entry_time = entry_time.replace(tzinfo=timezone.utc)

            bars_held = int((datetime.now(timezone.utc) - entry_time).total_seconds() / 900)

            # Update high/low watermarks
            if direction == "LONG":
                new_high = max(position.get("highest_price", entry_price), current_price)
                if new_high != position.get("highest_price"):
                    update_position(position["id"], highest_price=new_high)
                    position["highest_price"] = new_high
            else:
                new_low = min(position.get("lowest_price", entry_price), current_price)
                if new_low != position.get("lowest_price"):
                    update_position(position["id"], lowest_price=new_low)
                    position["lowest_price"] = new_low

            # Check SL/TP (use current price as both high and low for tick-level check)
            triggered, exit_price, reason = check_sl_tp(
                position, current_price,
                bar_high=current_price,
                bar_low=current_price,
            )
            if triggered:
                await self._close_position(position, exit_price, reason)
                continue

            # Check trailing stop
            high_wm = position.get("highest_price", entry_price)
            low_wm = position.get("lowest_price", entry_price)
            trail_hit, trail_price = should_trail_stop(position, current_price, high_wm, low_wm)
            if trail_hit:
                await self._close_position(position, trail_price, "TRAILING-STOP")
                continue

            # Max hold
            if bars_held >= MAX_HOLD_BARS:
                await self._close_position(position, current_price, "MAX-HOLD")

    # ============================================================
    # Proposal Expiry (every 1 minute)
    # ============================================================

    async def _expire_proposals(self) -> None:
        expired = expire_stale_proposals()
        for prop_id in expired:
            logger.log_proposal(prop_id, "", "", "expired")

    # ============================================================
    # On-demand Strategy Eval (/strategy command)
    # ============================================================

    async def _run_on_demand_strategy(self, pair: str) -> None:
        """Run a full pipeline for one pair on demand and send the eval."""
        from core.pair_scanner import scan_pair
        import asyncio

        semaphore = asyncio.Semaphore(1)
        loop = asyncio.get_event_loop()

        filter_result = await scan_pair(pair, semaphore, loop)
        if not filter_result or not filter_result.consensus:
            if self._app:
                await send_message(self._app.bot, f"No signal data available for {pair}.")
            return

        evaluation = evaluate_trade(
            symbol=pair,
            direction=filter_result.direction or "LONG",
            consensus=filter_result.consensus,
            backtest=filter_result.backtest,
            bank=get_bank(),
            free_capital=get_free_capital(),
            open_positions=get_open_positions(),
            daily_pnl=get_daily_pnl(),
            strategy_params=get_all_strategy_params(),
        )

        bt_dict = filter_result.backtest.to_dict() if filter_result.backtest else {}
        if self._app:
            await send_message(
                self._app.bot,
                formatters.strategy_eval_message(pair, evaluation, bt_dict),
            )

    # ============================================================
    # Signal Verify (/verify command — pure Python, no tokens)
    # ============================================================

    async def _run_verify(self, prop_id: str) -> None:
        """
        Re-run HMM for a pending proposal's pair and report whether the
        signal is still aligned. Pure Python — zero tokens used.
        """
        from core.pair_scanner import scan_pair
        from state.state_manager import get_pending_proposals
        from datetime import timezone

        proposals = get_pending_proposals()
        proposal = next((p for p in proposals if p["id"] == prop_id), None)

        if not proposal:
            if self._app:
                await send_message(
                    self._app.bot,
                    f"❌ Proposal {prop_id} not found or has expired.",
                )
            return

        pair = proposal["pair"]
        original_direction = proposal["direction"]
        snap = proposal.get("signal_snapshot", {})
        original_consensus = snap.get("consensus", 0)
        original_price = snap.get("entry_price", 0)

        # Time remaining on proposal
        expires = datetime.fromisoformat(proposal["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        remaining_secs = max(0, int((expires - datetime.now(timezone.utc)).total_seconds()))
        remaining_min = remaining_secs // 60
        remaining_sec = remaining_secs % 60

        if self._app:
            await send_message(
                self._app.bot,
                f"🔄 Re-checking {pair} signal... ({remaining_min}m {remaining_sec}s left to approve)",
            )

        # Re-run the HMM scan for this pair — pure Python
        semaphore = asyncio.Semaphore(1)
        loop = asyncio.get_event_loop()
        fresh = await scan_pair(pair, semaphore, loop)

        current_price = get_current_price(pair) or original_price

        if not fresh or not fresh.consensus:
            if self._app:
                await send_message(
                    self._app.bot,
                    formatters.verify_no_data(prop_id, pair, current_price, original_price, remaining_secs),
                )
            return

        if self._app:
            await send_message(
                self._app.bot,
                formatters.verify_result(
                    prop_id=prop_id,
                    pair=pair,
                    original_direction=original_direction,
                    original_consensus=original_consensus,
                    original_price=original_price,
                    current_price=current_price,
                    fresh_filter=fresh,
                    remaining_secs=remaining_secs,
                ),
            )

    # ============================================================
    # Strategy Review
    # ============================================================

    async def _run_strategy_review(self) -> None:
        try:
            from state.logger import get_trade_history
            history = get_trade_history(months=2)
            review = run_strategy_review(trade_history=history, current_backtest_results=[])
            self.pending_review = review
            if self._app:
                await send_message(self._app.bot, format_review_for_telegram(review))
        except Exception as exc:
            logger.error(f"Strategy review error: {exc}")
            if self._app:
                await send_message(self._app.bot, f"⚠️ Strategy review failed: {exc}")

    async def _weekly_review_check(self) -> None:
        from state.logger import get_latest_strategy_review
        last = get_latest_strategy_review()
        if not last:
            await self._run_strategy_review()
            return
        last_date = datetime.fromisoformat(last["review_date"])
        if (datetime.now(timezone.utc) - last_date).days >= REVIEW_INTERVAL_DAYS:
            await self._run_strategy_review()

    # ============================================================
    # Daily Jobs
    # ============================================================

    async def _daily_reset(self) -> None:
        """Reset daily counters and send daily summary."""
        if not self._daily_summary_sent and get_mode() == "FULL" and self._app:
            try:
                summary = build_daily_summary(
                    bank=get_bank(),
                    daily_pnl=get_daily_pnl(),
                    open_positions=get_open_positions(),
                    completed_trades_today=[],
                    scan_count=self._scan_count_today,
                    signals_fired=self._signals_today,
                )
                await send_message(
                    self._app.bot,
                    formatters.daily_summary_message(summary, get_bank(), get_daily_pnl()),
                )
            except Exception as exc:
                logger.error(f"Daily summary error: {exc}")

        self._scan_count_today = 0
        self._signals_today = 0
        self._daily_summary_sent = False

    async def _refresh_pairs(self) -> None:
        """Refresh the USDT pair list once per day."""
        self.usdt_pairs = fetch_usdt_pairs()
        logger.info(f"Pairs refreshed: {len(self.usdt_pairs)} USDT pairs")
