"""
bot/telegram_bot.py — Telegram bot interface.

Handles all inbound commands from the user and outbound notifications.
Runs as an async task alongside the orchestrator.

Security: all commands are validated against TELEGRAM_CHAT_ID —
only the configured user can control the bot.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Optional, Callable, Awaitable

from telegram import Update, Bot
from telegram.ext import (
    Application, CommandHandler, ContextTypes, MessageHandler, filters
)
from telegram.error import TelegramError

from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
from bot import formatters
from state import logger
from state.state_manager import (
    get_full_state, get_open_positions, get_pending_proposals,
    set_mode, set_paused, resolve_proposal, get_free_capital, get_bank,
    get_daily_pnl, get_debug, set_debug, get_allow_shorts, set_allow_shorts,
    get_scan_notifications, set_scan_notifications,
)
from trading.kraken_client import get_current_price
from config import get_all_strategy_params


# ============================================================
# Authorisation helper
# ============================================================

def _authorised(update: Update) -> bool:
    """Only allow messages from the configured chat ID."""
    chat_id = str(update.effective_chat.id)
    allowed = str(TELEGRAM_CHAT_ID)
    return chat_id == allowed


async def _deny(update: Update) -> None:
    await update.message.reply_text("Unauthorised.")
    logger.warn(f"Unauthorised Telegram access from {update.effective_chat.id}")


# ============================================================
# Command Handlers
# ============================================================

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    await update.message.reply_text(formatters.help_message())


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    await update.message.reply_text(formatters.help_message())


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    state = get_full_state()
    await update.message.reply_text(formatters.status_message(state))


async def cmd_trades(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    positions = get_open_positions()
    prices = {}
    for p in positions:
        price = get_current_price(p["pair"])
        if price:
            prices[p["pair"]] = price

    await update.message.reply_text(formatters.open_trades_message(positions, prices))


async def cmd_pending(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    proposals = get_pending_proposals()
    if not proposals:
        await update.message.reply_text("No pending proposals.")
        return

    lines = [f"⏳ PENDING PROPOSALS ({len(proposals)})\n"]
    for p in proposals:
        expires = datetime.fromisoformat(p["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        remaining = max(0, int((expires - datetime.now(timezone.utc)).total_seconds()))
        lines.append(
            f"  [{p['id']}]  {p['pair']}  {p['direction']}  "
            f"— {remaining}s remaining\n"
            f"  /approve {p['id']}  |  /reject {p['id']}"
        )

    await update.message.reply_text("\n".join(lines))


async def cmd_approve(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    # Resolve proposal ID from args or take the only pending one
    proposals = get_pending_proposals()
    if not proposals:
        await update.message.reply_text("No pending proposals to approve.")
        return

    args = context.args
    if args:
        prop_id = args[0]
        proposal = next((p for p in proposals if p["id"] == prop_id), None)
    else:
        if len(proposals) > 1:
            await update.message.reply_text(
                f"Multiple pending proposals. Specify ID:\n"
                + "\n".join(f"  /approve {p['id']} — {p['pair']} {p['direction']}" for p in proposals)
            )
            return
        proposal = proposals[0]
        prop_id = proposal["id"]

    if not proposal:
        await update.message.reply_text(f"Proposal {prop_id} not found or expired.")
        return

    # Signal the orchestrator via a shared queue (injected at bot start)
    approval_queue: asyncio.Queue = context.bot_data.get("approval_queue")
    if approval_queue:
        await approval_queue.put(("approve", prop_id))
        await update.message.reply_text(f"✅ Approval sent for {prop_id}. Executing...")
    else:
        await update.message.reply_text("Approval queue not available.")


async def cmd_reject(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    proposals = get_pending_proposals()
    args = context.args

    if args:
        prop_id = args[0]
    elif proposals:
        prop_id = proposals[0]["id"]
    else:
        await update.message.reply_text("No pending proposals.")
        return

    resolve_proposal(prop_id, "rejected")
    proposal = next((p for p in proposals if p["id"] == prop_id), None)
    symbol = proposal["pair"] if proposal else prop_id
    await update.message.reply_text(formatters.proposal_rejected(prop_id, symbol))
    logger.log_proposal(prop_id, symbol, "", "rejected")


async def cmd_exit(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args:
        await update.message.reply_text("Usage: /exit BTC/USDT")
        return

    pair = args[0].upper()
    positions = get_open_positions()
    position = next((p for p in positions if p["pair"] == pair), None)

    if not position:
        await update.message.reply_text(f"No open position found for {pair}.")
        return

    await update.message.reply_text(f"Evaluating exit for {pair}... (this uses tokens)")

    # Signal the orchestrator
    exit_queue: asyncio.Queue = context.bot_data.get("exit_queue")
    if exit_queue:
        await exit_queue.put(("exit", pair))
    else:
        await update.message.reply_text("Exit queue not available.")


async def cmd_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args:
        await update.message.reply_text("Usage: /strategy BTC/USDT")
        return

    pair = args[0].upper()
    await update.message.reply_text(f"Running strategy evaluation for {pair}... (uses tokens)")

    strategy_queue: asyncio.Queue = context.bot_data.get("strategy_queue")
    if strategy_queue:
        await strategy_queue.put(("strategy", pair))


async def cmd_evaluate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args or args[0].lower() not in ("on", "off"):
        await update.message.reply_text("Usage: /evaluate on  or  /evaluate off")
        return

    mode = "FULL" if args[0].lower() == "on" else "NOTIFY_ONLY"
    set_mode(mode)
    await update.message.reply_text(
        f"Mode set to {mode}.\n"
        f"{'Full evaluations and proposals enabled.' if mode == 'FULL' else 'Trade proposals only — no AI evaluations.'}"
    )


async def cmd_pause(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    set_paused(True)
    await update.message.reply_text("⏸ System paused. No new entries will be opened.")


async def cmd_resume(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    set_paused(False)
    await update.message.reply_text("▶️ System resumed. Scanning for entries.")


async def cmd_config(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    params = get_all_strategy_params()
    await update.message.reply_text(formatters.config_message(params))


async def cmd_review(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    await update.message.reply_text("🔄 Strategy review triggered. This may take a minute...")

    review_queue: asyncio.Queue = context.bot_data.get("review_queue")
    if review_queue:
        await review_queue.put(("review", None))


async def cmd_debug(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args or args[0].lower() not in ("on", "off"):
        current = "on" if get_debug() else "off"
        await update.message.reply_text(
            f"Debug mode is currently: {current}\n"
            f"Usage: /debug on  or  /debug off"
        )
        return

    enabled = args[0].lower() == "on"
    set_debug(enabled)
    if enabled:
        await update.message.reply_text(
            "🔍 Debug ON — each pair's scan result will print to the console "
            "in real time (consensus score, backtest stats, filter outcome)."
        )
    else:
        await update.message.reply_text(
            "Debug OFF — console is quiet. Activity still logged to daily log files."
        )


async def cmd_verify(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    proposals = get_pending_proposals()
    if not proposals:
        await update.message.reply_text("No pending proposals to verify.")
        return

    args = context.args
    if args:
        prop_id = args[0]
        proposal = next((p for p in proposals if p["id"] == prop_id), None)
        if not proposal:
            await update.message.reply_text(
                f"Proposal {prop_id} not found or already expired.\n"
                + (f"Active proposals: " + ", ".join(p["id"] for p in proposals) if proposals else "")
            )
            return
    else:
        if len(proposals) > 1:
            await update.message.reply_text(
                f"Multiple pending proposals — specify one:\n"
                + "\n".join(f"  /verify {p['id']} — {p['pair']} {p['direction']}" for p in proposals)
            )
            return
        prop_id = proposals[0]["id"]

    verify_queue: asyncio.Queue = context.bot_data.get("verify_queue")
    if verify_queue:
        await verify_queue.put(("verify", prop_id))
    else:
        await update.message.reply_text("Verify queue not available.")


async def cmd_scans(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args or args[0].lower() not in ("on", "off"):
        current = "on" if get_scan_notifications() else "off"
        await update.message.reply_text(
            f"Scan summaries are currently: {current}\n"
            f"Usage: /scans on  or  /scans off\n\n"
            f"The scanner still runs every 15 min either way — "
            f"trade proposals are always sent regardless of this setting."
        )
        return

    enabled = args[0].lower() == "on"
    set_scan_notifications(enabled)

    if enabled:
        await update.message.reply_text(
            "✅ Scan summaries ON\n"
            "You'll get a message every 15 min with pairs scanned and signal count."
        )
    else:
        await update.message.reply_text(
            "🔕 Scan summaries OFF\n"
            "Scanner still runs every 15 min. Trade proposals will still come through — "
            "you just won't get the summary message each cycle."
        )


async def cmd_shorts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)

    args = context.args
    if not args or args[0].lower() not in ("on", "off"):
        current = "on" if get_allow_shorts() else "off"
        await update.message.reply_text(
            f"Short selling is currently: {current}\n"
            f"Usage: /shorts on  or  /shorts off\n\n"
            f"⚠️ Enabling shorts requires Kraken margin trading to be active on your account. "
            f"Without it, short orders will be rejected by Kraken with 'Insufficient funds'."
        )
        return

    enabled = args[0].lower() == "on"
    set_allow_shorts(enabled)

    if enabled:
        await update.message.reply_text(
            "⚠️ SHORT SELLING ENABLED\n\n"
            "Short signals will now be evaluated and proposed.\n"
            "Make sure Kraken margin trading is active on your account — "
            "short orders will fail otherwise."
        )
    else:
        await update.message.reply_text(
            "✅ Short selling disabled.\n"
            "Only LONG signals will be evaluated. Short signals are silently skipped."
        )


async def cmd_reviewapprove(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    review_queue: asyncio.Queue = context.bot_data.get("review_queue")
    if review_queue:
        await review_queue.put(("reviewapprove", None))
    await update.message.reply_text("Applying strategy review changes...")


async def cmd_reviewreject(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return await _deny(update)
    review_queue: asyncio.Queue = context.bot_data.get("review_queue")
    if review_queue:
        await review_queue.put(("reviewreject", None))
    await update.message.reply_text("Strategy review rejected. Keeping current params.")


async def cmd_unknown(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _authorised(update):
        return
    await update.message.reply_text(f"Unknown command. Send /help for the command list.")


# ============================================================
# Bot Application Builder
# ============================================================

def build_application(
    approval_queue: asyncio.Queue,
    exit_queue: asyncio.Queue,
    strategy_queue: asyncio.Queue,
    review_queue: asyncio.Queue,
    verify_queue: asyncio.Queue,
) -> Application:
    """
    Build and configure the Telegram Application.
    Queues are shared with the orchestrator for cross-task communication.
    """
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Inject shared queues into bot_data
    app.bot_data["approval_queue"] = approval_queue
    app.bot_data["exit_queue"] = exit_queue
    app.bot_data["strategy_queue"] = strategy_queue
    app.bot_data["review_queue"] = review_queue
    app.bot_data["verify_queue"] = verify_queue

    # Register handlers
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("trades", cmd_trades))
    app.add_handler(CommandHandler("pending", cmd_pending))
    app.add_handler(CommandHandler("approve", cmd_approve))
    app.add_handler(CommandHandler("reject", cmd_reject))
    app.add_handler(CommandHandler("exit", cmd_exit))
    app.add_handler(CommandHandler("strategy", cmd_strategy))
    app.add_handler(CommandHandler("evaluate", cmd_evaluate))
    app.add_handler(CommandHandler("pause", cmd_pause))
    app.add_handler(CommandHandler("resume", cmd_resume))
    app.add_handler(CommandHandler("config", cmd_config))
    app.add_handler(CommandHandler("debug", cmd_debug))
    app.add_handler(CommandHandler("verify", cmd_verify))
    app.add_handler(CommandHandler("scans", cmd_scans))
    app.add_handler(CommandHandler("shorts", cmd_shorts))
    app.add_handler(CommandHandler("review", cmd_review))
    app.add_handler(CommandHandler("reviewapprove", cmd_reviewapprove))
    app.add_handler(CommandHandler("reviewreject", cmd_reviewreject))
    app.add_handler(MessageHandler(filters.COMMAND, cmd_unknown))

    return app


# ============================================================
# Notification sender (called by orchestrator)
# ============================================================

async def send_message(bot: Bot, text: str) -> None:
    """Send a message to the configured chat. Silently logs errors."""
    try:
        # Telegram messages have a 4096 char limit — split if needed
        if len(text) <= 4096:
            await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=text)
        else:
            for i in range(0, len(text), 4096):
                await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=text[i:i+4096])
    except TelegramError as exc:
        logger.error(f"Telegram send failed: {exc}")
