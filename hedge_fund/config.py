"""Hedge Fund Manager configuration."""

import os
from pathlib import Path

HF_HOME = Path(__file__).resolve().parent.parent / "logs"

PORTFOLIO_PATH = HF_HOME / "portfolio.json"
WATCHLIST_PATH = HF_HOME / "watchlist.json"
TRADES_PATH = HF_HOME / "trades.jsonl"
CYCLES_PATH = HF_HOME / "cycles.jsonl"
LOG_PATH = HF_HOME / "hedge_fund.log"
AUDIT_DIR = HF_HOME / "audit"  # one markdown file per cycle

# Starting virtual capital for the paper portfolio (USD)
STARTING_CAPITAL = 100_000.0

# Default tickers to analyze on first launch (production: BTC-only)
DEFAULT_WATCHLIST = ["BTC-USD"]

# Hard risk limit: no single position may exceed this fraction of portfolio value
MAX_POSITION_PCT = 0.25  # 25%

# Portfolio-level cap on gross short notional (Σ short liability / total value).
# Prevents stacking many per-ticker shorts that each credit cash and inflate headroom.
MAX_GROSS_SHORT_PCT = 1.0  # 100%

# Trading window (America/Los_Angeles — handles PST / PDT automatically)
MARKET_OPEN_HOUR = 6    # 6 AM
MARKET_CLOSE_HOUR = 17  # 5 PM (exclusive)

# How often to run a full baseline analysis cycle during the trading window.
#
# Sized to the holding horizon. At a 3-10 day hold, re-running the whole
# multi-agent pipeline hourly mostly re-derives a view that has not changed —
# the analyst reports on a daily-bar swing setup look much the same at 10am and
# 11am. Twice a day covers the open and the afternoon; anything genuinely new
# in between arrives through the monitor as a trigger cycle, which is what it
# is for.
CYCLE_INTERVAL_MINUTES = 330  # 5.5h → ~2 baselines per trading window

# How often to review OPEN positions between baselines. This is the cheap loop:
# one LLM call per open position, checking the invalidation conditions
# registered at entry rather than re-running the analyst stack. Set to 0 to
# disable. Positions the fund does not hold are not reviewed.
POSITION_REVIEW_INTERVAL_MINUTES = 60

# ── Fast intraday monitor (alert-only — it never trades) ──────────────────
# The monitor ticks every MONITOR_INTERVAL_MINUTES, batch-fetches prices and
# volume for the watchlist with NO LLM calls, and triggers a full analysis
# cycle for individual tickers when something interesting happens.
MONITOR_INTERVAL_MINUTES = 5

# Triggers — any one of these fires a full analysis for that ticker
MONITOR_PRICE_MOVE_PCT = 1.0          # % move since the ticker's last full analysis
MONITOR_VOLUME_SPIKE_RATIO = 2.5      # latest bar volume vs trailing average
MONITOR_STOP_LOSS_PCT = 5.0           # unrealized loss on an open position (%)
MONITOR_TAKE_PROFIT_PCT = 8.0         # unrealized gain on an open position (%)

# Per-ticker cooldown after a full analysis or trigger so a volatile ticker
# doesn't re-trigger on every monitor tick.
MONITOR_TRIGGER_COOLDOWN_MINUTES = 30

# How many per-ticker agent graphs may run concurrently within one cycle
TICKER_CONCURRENCY = 4

# ── Strategy horizon ──────────────────────────────────────────────────────
# The desk trades swing, not intraday and not position. Every agent is told
# this so stops, targets, and catalysts are sized to the same window instead
# of the market analyst reasoning in hours while the researchers reason in
# quarters. Also drives the ATR stop multiple: at a multi-day hold a stop
# inside one ATR is taken out by ordinary noise.
HOLDING_HORIZON = "3-10 trading days (swing)"
SWING_STOP_ATR_MULTIPLE = 2.0

# Default stop-loss / take-profit when agents omit explicit price levels.
# Long: stop below entry, TP above.  Short: stop above entry, TP below.
DEFAULT_LONG_STOP_LOSS_PCT = 5.0
DEFAULT_LONG_TAKE_PROFIT_PCT = 15.0
DEFAULT_SHORT_STOP_LOSS_PCT = 5.0
DEFAULT_SHORT_TAKE_PROFIT_PCT = 15.0

# Dynamic model tiers — chosen automatically before each cycle
QUIET_THINK_LLM = "deepseek-v4-flash"   # fast/cheap — all-Hold signals, calm market
ACTIVE_THINK_LLM = "deepseek-reasoner"  # deep reasoning — price surge or Buy/Sell signal
PRICE_MOVE_THRESHOLD_PCT = 1.5          # % move on any ticker that triggers active mode

# TradingAgentsGraph config keys overridden for the hedge fund runner.
# These are merged on top of DEFAULT_CONFIG; do NOT put "debug" here
# because it is a constructor arg, not a config key.
TRADINGAGENTS_CONFIG_OVERRIDES: dict = {
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "analyst_concurrency_limit": 4,  # run all four analysts in parallel
    # Agents were writing "very detailed and nuanced" reports that the manager
    # prompt then clipped to a few hundred characters — paying for long prose
    # twice (generation, then downstream context) and discarding most of it.
    # Cap generation instead of truncating after the fact.
    "concise_outputs": True,
    "output_max_paragraphs": 3,
    # Cap LLM↔tool round trips per analyst — the market analyst's indicator
    # loop is the heaviest sequential chain in the whole pipeline.
    "max_tool_rounds": 6,
    # Hard timeout (seconds) on every LLM API call so a hanging request
    # cannot stall an intraday cycle.
    "llm_timeout": 180,
}
