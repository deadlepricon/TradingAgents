"""Hedge Fund Manager — automated paper trading layer on top of TradingAgents.

Quickstart
----------
    from hedge_fund import HedgeFundSession

    # Default: uses DEFAULT_CONFIG + persisted watchlist
    session = HedgeFundSession()
    result = session.run_cycle()
    print(result.summary())

    # With runtime overrides:
    session = HedgeFundSession(
        config={"llm_provider": "anthropic", "quick_think_llm": "claude-opus-4"},
        tickers=["NVDA", "AAPL", "BTC-USD"],
        starting_capital=50_000,
    )
    result = session.run_cycle(trade_date="2026-06-04")

    # Start the daily scheduler loop (blocking):
    session.start()

    # Single immediate cycle (useful in notebooks / scripts):
    session.start(run_once=True)

CLI
---
    python -m hedge_fund.main             # start the daily loop
    python -m hedge_fund.main --run-now   # single immediate cycle
    python -m hedge_fund.main --status    # print portfolio + last cycle
    python -m hedge_fund.main --help      # all options
"""

from hedge_fund.session import CycleResult, HedgeFundSession, OrderResult, SignalResult, load_last_cycle
from hedge_fund.portfolio import Portfolio
from hedge_fund.watchlist import Watchlist

__all__ = [
    "HedgeFundSession",
    "CycleResult",
    "SignalResult",
    "OrderResult",
    "Portfolio",
    "Watchlist",
    "load_last_cycle",
]
