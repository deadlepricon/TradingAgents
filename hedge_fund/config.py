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

# Default tickers to analyze on first launch
DEFAULT_WATCHLIST = ["AAPL", "NVDA", "MSFT", "BTC-USD", "ETH-USD"]

# Hard risk limit: no single position may exceed this fraction of portfolio value
MAX_POSITION_PCT = 0.25  # 25%

# Trading window (America/Los_Angeles — handles PST / PDT automatically)
MARKET_OPEN_HOUR = 6    # 6 AM
MARKET_CLOSE_HOUR = 17  # 5 PM (exclusive)

# How often to run an analysis cycle during the trading window (minutes)
CYCLE_INTERVAL_MINUTES = 30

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
}
