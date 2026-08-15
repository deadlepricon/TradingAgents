"""Backtest configuration."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from hedge_fund.config import QUIET_THINK_LLM, STARTING_CAPITAL, TRADINGAGENTS_CONFIG_OVERRIDES
from tradingagents.default_config import DEFAULT_CONFIG


BACKTEST_HOME = Path(__file__).resolve().parent / "results"
BATCH_HOME = BACKTEST_HOME / "batch"

# Default universe for --batch (mix of crypto + large-cap US)
DEFAULT_SAMPLE_TICKERS: List[str] = [
    "BTC-USD",
    "ETH-USD",
    "NVDA",
    "AAPL",
    "MSFT",
    "TSLA",
    "GOOGL",
    "AMZN",
    "META",
    "SPY",
]


@dataclass
class BacktestConfig:
    """Configuration for a walk-forward backtest run."""

    ticker: str = "BTC-USD"
    n_days: int = 50
    holding_days: int = 5
    leverage: float = 5.0
    position_pct: float = 0.10
    starting_capital: float = STARTING_CAPITAL
    model: str = QUIET_THINK_LLM
    # "catalyst" supersedes the separate "news" + "fundamentals" analysts.
    # Sentiment is left out of the backtest default because its pipeline reads
    # live social feeds, which cannot be replayed for a historical date.
    analysts: List[str] = field(
        default_factory=lambda: ["market", "catalyst"]
    )
    hold_threshold: float = 0.02
    end_buffer_days: int = 7
    results_dir: Path = field(default_factory=lambda: BACKTEST_HOME)
    resume: bool = False
    dry_run: bool = False
    report_only: bool = False
    # Explicit day list (sorted ascending). When set, overrides n_days sampling.
    run_days: Optional[List[str]] = field(default=None, repr=False)
    sample_pool_days: int = 120
    random_seed: Optional[int] = None
    concise_outputs: bool = True

    def cache_dir(self) -> Path:
        safe = self.ticker.replace("/", "_")
        return self.results_dir / safe / "days"

    def tradingagents_config(self) -> dict:
        """Build a TradingAgentsGraph config dict for backtest runs."""
        cfg = DEFAULT_CONFIG.copy()
        cfg.update(TRADINGAGENTS_CONFIG_OVERRIDES)
        cfg["llm_provider"] = "deepseek"
        cfg["deep_think_llm"] = self.model
        cfg["quick_think_llm"] = self.model
        cfg["checkpoint_enabled"] = False
        cfg["temperature"] = 0.0
        cfg["concise_outputs"] = self.concise_outputs
        if self.concise_outputs:
            cfg["news_article_limit"] = min(cfg.get("news_article_limit", 20), 10)
            cfg["global_news_article_limit"] = min(
                cfg.get("global_news_article_limit", 10), 5
            )

        if os.environ.get("ALPHA_VANTAGE_API_KEY"):
            cfg["data_vendors"] = {
                **cfg.get("data_vendors", {}),
                "news_data": "alpha_vantage",
            }

        run_memory = tempfile.mkdtemp(prefix="backtest_memory_")
        cfg["memory_log_path"] = os.path.join(run_memory, "trading_memory.md")
        cfg["results_dir"] = str(self.results_dir / self.ticker.replace("/", "_") / "agent_logs")
        return cfg

    def asset_type(self) -> str:
        return "crypto" if self.ticker.upper().endswith("-USD") else "stock"

    def benchmark_ticker(self) -> str:
        """Benchmark for alpha; crypto uses ETH-USD as a simple peer baseline."""
        if self.asset_type() == "crypto":
            return "ETH-USD"
        return "SPY"
