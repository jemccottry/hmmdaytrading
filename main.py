"""
main.py — Entry point.

Run with:  uv run main.py
"""

import asyncio
import sys

from config import TRADING_MODE, DEBUG
from state import logger
from orchestrator import Orchestrator


def main():
    print("=" * 60)
    print("  HMM Day Trading System")
    print(f"  Mode    : {TRADING_MODE.upper()}")
    print(f"  Debug   : {DEBUG}")
    print("=" * 60)

    logger.info("System starting", {"mode": TRADING_MODE, "debug": DEBUG})

    orch = Orchestrator()
    try:
        asyncio.run(orch.start())
    except KeyboardInterrupt:
        logger.info("System stopped by user")
        print("\nShutdown complete.")
    except Exception as exc:
        # Swallow the telegram shutdown complaint on Ctrl+C
        if "still running" in str(exc).lower():
            logger.info("System stopped by user")
            print("\nShutdown complete.")
        else:
            logger.error(f"Fatal error: {exc}")
            print(f"\nFatal error: {exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()
