# HMM Day Trading System

A multi-timeframe Hidden Markov Model (HMM) day trading system for Kraken Pro. Scans all USDT pairs every 15 minutes, backtests qualifying signals in pure Python, then uses Claude (via OpenRouter) to evaluate the strategy before sending a trade proposal to you via Telegram for approval.

---

## How It Works

```
Every 15 minutes (cron: :00, :15, :30, :45)
  └── Fetch live Kraken account balance
  └── Scan all USDT pairs in parallel (async, up to 5 concurrent)
        └── Compute 9 indicators across 4 timeframes (1D, 4H, 1H, 15m)
        └── Train HMM + build multi-TF consensus score
        └── [FAIL] Below threshold → log and skip (no tokens used)
        └── [PASS] Run backtest (WR > 45%, PF > 1.2, MaxDD < -15%)
              └── [FAIL] Below threshold → log and skip (no tokens used)
              └── [PASS] Call Claude for strategy evaluation (tokens used here)
                    └── Send trade proposal to Telegram with 15-min approval window
```

Trade proposals expire at the next scan boundary. Use `/verify <id>` to re-check if a signal is still valid before approving.

---

## Prerequisites

- **Kraken Pro account** with API key (trade + query permissions)
- **Telegram bot** — create one via [@BotFather](https://t.me/BotFather)
- **OpenRouter account** — for Claude Sonnet access
- **Python 3.12+** and [uv](https://docs.astral.sh/uv/)

---

## Setup

**1. Clone and install dependencies**
```bash
git clone <repo-url>
cd hmmdaytrading
uv sync
```

**2. Configure environment variables**

Copy the example and fill in your keys:
```bash
cp .env.example .env
```

```env
# Kraken Pro
KRAKEN_API_KEY=your_kraken_api_key
KRAKEN_API_SECRET=your_kraken_api_secret

# Telegram
TELEGRAM_BOT_TOKEN=your_bot_token_from_botfather
TELEGRAM_CHAT_ID=your_numeric_user_id   # message @userinfobot to get this

# OpenRouter (Claude)
OPENROUTER_API_KEY=your_openrouter_key

# System
TRADING_MODE=paper   # paper = no real orders placed | live = real orders
DEBUG=false
```

> Get your numeric Telegram user ID by messaging [@userinfobot](https://t.me/userinfobot).
> TELEGRAM_CHAT_ID must be numeric — not a username.

**3. Start the bot on Telegram**

Send `/start` to your bot in Telegram before running the system. The bot cannot message you until you initiate the conversation.

**4. Run**
```bash
uv run main.py
```

---

## Telegram Commands

### Trade Management
| Command | Description |
|---|---|
| `/approve <id>` | Approve a pending trade proposal |
| `/reject <id>` | Reject a pending trade proposal |
| `/verify <id>` | Re-run HMM on the pair — checks if signal is still valid (no tokens) |
| `/pending` | List all pending proposals with time remaining |
| `/trades` | Open positions with live unrealized P&L |
| `/exit <PAIR>` | Evaluate and execute an exit (e.g. `/exit BTC/USDT`) |

### Analysis
| Command | Description |
|---|---|
| `/strategy <PAIR>` | On-demand full Claude evaluation for any pair |
| `/review` | Trigger an immediate strategy parameter review |
| `/reviewapprove` | Apply Claude's suggested strategy parameter changes |
| `/reviewreject` | Keep current parameters |

### Account & Status
| Command | Description |
|---|---|
| `/status` | Live account balance, free capital, daily P&L, all toggle states |
| `/config` | Current strategy parameters |

### Toggles
| Command | Description |
|---|---|
| `/evaluate on\|off` | Full AI evaluations vs trade proposals only (saves tokens) |
| `/scans on\|off` | 15-min scan summaries (trade proposals always come through) |
| `/shorts on\|off` | Enable or disable short signals (requires Kraken margin) |
| `/debug on\|off` | Console verbosity — prints each pair result in real time |
| `/pause` / `/resume` | Halt or resume new trade entries |

---

## Architecture

```
hmm_daytrading/
├── main.py                     # Entry point
├── config.py                   # All configurable parameters + cron schedules
├── orchestrator.py             # Main async coordination loop
│
├── core/
│   ├── indicators.py           # 9 technical indicators, adaptive periods per TF
│   ├── hmm_engine.py           # HMM training + multi-timeframe consensus
│   ├── backtester.py           # Backtest engine (pure Python, no tokens)
│   ├── signal_filter.py        # 3-stage gate: consensus → backtest → risk
│   └── pair_scanner.py         # Async parallel scanner for all USDT pairs
│
├── ai/
│   ├── evaluator.py            # Claude via OpenRouter (tokens start here)
│   └── strategy_reviewer.py    # Weekly strategy review with news context
│
├── trading/
│   ├── kraken_client.py        # Live balance fetch + order placement
│   └── risk_manager.py         # Position sizing, daily loss cap, hard limits
│
├── bot/
│   ├── telegram_bot.py         # All commands + approval flow
│   └── formatters.py           # Message formatting
│
├── state/
│   ├── state_manager.py        # JSON state (bank always from live Kraken)
│   └── logger.py               # Daily rotating logs
│
└── data/
    ├── state.json              # Open trades, pending proposals, cooldowns
    ├── config_overrides.json   # Strategy params (editable by weekly review)
    └── logs/
        ├── YYYY-MM-DD.log      # Daily activity log
        ├── trades_YYYY-MM.json # Monthly trade history
        └── strategy_reviews/   # Weekly review snapshots
```

---

## Scheduled Jobs (America/New_York)

| Job | Schedule | Description |
|---|---|---|
| Pair scan | `:00, :15, :30, :45` | Scan all USDT pairs, generate proposals |
| Position monitor | Every minute | Check SL/TP/trailing stops on open positions |
| Expire proposals | Every minute | Clean up proposals past the 15-min window |
| Daily reset | `10:00 PM` | Send daily report, reset daily P&L counter |
| Refresh pairs list | `6:00 AM` | Re-discover all USDT pairs on Kraken |
| Weekly strategy review | `Monday 8:00 AM` | News-informed parameter review via Claude |

---

## Strategy Configuration

All strategy parameters live in `data/config_overrides.json` and can be updated by the weekly review (with your approval via `/reviewapprove`):

```json
{
  "entry_consensus_thresh": 0.55,
  "exit_consensus_thresh": -0.20,
  "stop_loss_pct": 0.012,
  "take_profit_pct": 0.025,
  "position_size_pct": 0.15,
  "max_concurrent_trades": 3,
  "backtest_min_win_rate": 0.45,
  "backtest_min_profit_factor": 1.2,
  "backtest_max_drawdown": -15.0
}
```

---

## Token Usage

Claude is only called **after** a signal passes both the HMM consensus gate and the backtest quality gate. Typical usage:

| Operation | Tokens | Frequency |
|---|---|---|
| Scan 47 pairs (HMM + backtest) | 0 | Every 15 min |
| Qualifying signal evaluation | ~1,000–1,500 | Per qualifying signal |
| `/strategy` on-demand | ~1,200 | Manual only |
| Weekly strategy review | ~2,500 | Weekly |
| Daily summary (FULL mode) | ~700 | Daily |

Use `/evaluate off` to suppress Claude calls entirely and receive raw trade proposals only.

---

## Trading Modes

| Mode | Orders | Balance |
|---|---|---|
| `paper` | Simulated (no real orders placed) | Always fetched live from Kraken |
| `live` | Real orders on Kraken Pro | Always fetched live from Kraken |

Set `TRADING_MODE=live` in `.env` when ready for live trading. Balance is always read from Kraken regardless of mode — if you deposit funds, it will be reflected in the next scan.

---

## Known Notes

- **Short selling** requires a Kraken margin account. Toggle with `/shorts on|off`.
- `"Model not converging"` in logs is Kraken OHLCV pagination noise — not an HMM issue.
- The approval window covers the full 15-minute scan period. Use `/verify <id>` before approving to confirm the signal is still valid.
- Cron schedules run in `America/New_York` timezone and automatically handle EST/EDT transitions.
