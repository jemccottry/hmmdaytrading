"""
trading/kraken_client.py — Kraken Pro API wrapper.

Handles:
  - Live account balance fetch (called every scan cycle)
  - USDT pair discovery
  - Order placement and cancellation
  - Open order reconciliation with state.json

In TRADING_MODE=paper, order calls are simulated and logged
but nothing is sent to Kraken.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import ccxt

from config import KRAKEN_API_KEY, KRAKEN_API_SECRET, TRADING_MODE, DEBUG
from state import logger


@dataclass
class AccountBalance:
    usdt_free: float          # Available USDT for new trades
    usdt_reserved: float      # USDT locked in open orders
    usdt_total: float         # usdt_free + usdt_reserved
    asset_holdings: dict      # {asset: amount} for all non-zero balances


@dataclass
class OrderResult:
    success: bool
    order_id: str
    symbol: str
    side: str
    price: float
    amount: float
    cost: float               # price * amount
    paper: bool               # True if this was a paper trade
    error: str = ""


def _make_exchange() -> ccxt.kraken:
    return ccxt.kraken({
        "apiKey": KRAKEN_API_KEY,
        "secret": KRAKEN_API_SECRET,
        "enableRateLimit": True,
        "rateLimit": 2000,
    })


def _make_public_exchange() -> ccxt.kraken:
    """No-auth exchange for public endpoints (pair discovery, OHLCV)."""
    return ccxt.kraken({"enableRateLimit": True, "rateLimit": 2000})


# ============================================================
# Account Balance
# ============================================================

def fetch_account_balance() -> AccountBalance:
    """
    Fetch live USDT balance from Kraken Pro.
    Always hits the real Kraken API regardless of TRADING_MODE —
    paper mode only affects order placement, not balance reads.
    """

    try:
        exchange = _make_exchange()
        balance = exchange.fetch_balance()

        usdt_free = float(balance.get("USDT", {}).get("free", 0) or 0)
        usdt_used = float(balance.get("USDT", {}).get("used", 0) or 0)
        usdt_total = float(balance.get("USDT", {}).get("total", 0) or 0)

        # Collect non-zero non-USDT holdings
        holdings = {}
        for asset, info in balance.items():
            if asset in ("info", "free", "used", "total", "USDT"):
                continue
            if isinstance(info, dict):
                amt = float(info.get("total", 0) or 0)
                if amt > 0:
                    holdings[asset] = amt

        return AccountBalance(
            usdt_free=usdt_free,
            usdt_reserved=usdt_used,
            usdt_total=usdt_total,
            asset_holdings=holdings,
        )

    except Exception as exc:
        logger.error("Failed to fetch Kraken balance", {"error": str(exc)})
        # Return last known values rather than crashing the scan
        from state.state_manager import get_bank, get_free_capital
        bank = get_bank() or 0.0
        free = get_free_capital() or 0.0
        return AccountBalance(
            usdt_free=free,
            usdt_reserved=bank - free,
            usdt_total=bank,
            asset_holdings={},
        )


# ============================================================
# USDT Pair Discovery
# ============================================================

def fetch_usdt_pairs() -> list[str]:
    """
    Discover all active USDT-quoted spot pairs on Kraken.
    Returns ccxt-formatted symbols like "BTC/USDT", "ETH/USDT", etc.
    """
    try:
        exchange = _make_public_exchange()
        markets = exchange.load_markets()

        pairs = []
        for symbol, market in markets.items():
            if (
                market.get("quote") == "USDT"
                and market.get("spot", True)
                and market.get("active", True)
                and "/" in symbol
                and ".d" not in symbol  # exclude dark pool
            ):
                pairs.append(symbol)

        pairs.sort()
        logger.info(f"Discovered {len(pairs)} USDT pairs on Kraken")
        return pairs

    except Exception as exc:
        logger.error("Failed to fetch USDT pairs", {"error": str(exc)})
        # Fallback to a known good set
        return [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT",
            "ADA/USDT", "DOT/USDT", "AVAX/USDT", "LINK/USDT",
            "MATIC/USDT", "ATOM/USDT", "DOGE/USDT", "LTC/USDT",
        ]


# ============================================================
# Order Placement
# ============================================================

def place_market_order(
    symbol: str,
    side: str,          # "buy" or "sell"
    size_usd: float,
    current_price: float,
) -> OrderResult:
    """
    Place a market order on Kraken Pro.
    In paper mode, logs the simulated order and returns a fake result.
    """
    amount = size_usd / current_price

    if TRADING_MODE == "paper":
        order_id = f"PAPER-{int(time.time())}"
        logger.trade(
            f"PAPER ORDER: {side.upper()} {amount:.6f} {symbol} @ ~${current_price:,.2f} (${size_usd:.2f})",
            {"order_id": order_id, "paper": True},
        )
        return OrderResult(
            success=True, order_id=order_id,
            symbol=symbol, side=side,
            price=current_price, amount=amount, cost=size_usd,
            paper=True,
        )

    try:
        exchange = _make_exchange()
        order = exchange.create_market_order(symbol, side, amount)

        filled_price = float(order.get("average") or order.get("price") or current_price)
        filled_amount = float(order.get("filled") or amount)
        cost = float(order.get("cost") or size_usd)
        order_id = str(order.get("id", ""))

        logger.trade(
            f"LIVE ORDER: {side.upper()} {filled_amount:.6f} {symbol} @ ${filled_price:,.2f} (${cost:.2f})",
            {"order_id": order_id, "paper": False},
        )
        return OrderResult(
            success=True, order_id=order_id,
            symbol=symbol, side=side,
            price=filled_price, amount=filled_amount, cost=cost,
            paper=False,
        )

    except Exception as exc:
        logger.error(f"Order failed: {side} {symbol}", {"error": str(exc), "size_usd": size_usd})
        return OrderResult(
            success=False, order_id="", symbol=symbol,
            side=side, price=current_price, amount=0, cost=0,
            paper=False, error=str(exc),
        )


def close_position(
    symbol: str,
    direction: str,     # "LONG" or "SHORT"
    amount: float,
    current_price: float,
) -> OrderResult:
    """Close an open position by placing the opposite market order."""
    side = "sell" if direction == "LONG" else "buy"
    size_usd = amount * current_price
    return place_market_order(symbol, side, size_usd, current_price)


# ============================================================
# Open Order Reconciliation
# ============================================================

def fetch_open_orders() -> list[dict]:
    """Fetch open orders from Kraken for reconciliation with state.json."""
    if TRADING_MODE == "paper":
        return []

    try:
        exchange = _make_exchange()
        orders = exchange.fetch_open_orders()
        return [
            {
                "id": o["id"],
                "symbol": o["symbol"],
                "side": o["side"],
                "amount": o["amount"],
                "price": o.get("price"),
                "status": o["status"],
            }
            for o in orders
        ]
    except Exception as exc:
        logger.error("Failed to fetch open orders", {"error": str(exc)})
        return []


def get_current_price(symbol: str) -> Optional[float]:
    """Fetch the latest ticker price for a symbol."""
    try:
        exchange = _make_public_exchange()
        ticker = exchange.fetch_ticker(symbol)
        return float(ticker["last"])
    except Exception as exc:
        logger.error(f"Failed to fetch price for {symbol}", {"error": str(exc)})
        return None
