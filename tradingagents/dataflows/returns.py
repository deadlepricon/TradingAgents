"""Shared forward-return helpers for reflection and backtesting."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional, Tuple

import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_forward_return(
    ticker: str,
    trade_date: str,
    holding_days: int = 5,
    benchmark: str = "SPY",
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    """Fetch raw and alpha return over ``holding_days`` from ``trade_date``.

    Returns ``(raw_return, alpha_return, actual_holding_days)`` or
    ``(None, None, None)`` when price data is unavailable.
    """
    try:
        start = datetime.strptime(trade_date, "%Y-%m-%d")
        end = start + timedelta(days=holding_days + 7)
        end_str = end.strftime("%Y-%m-%d")

        stock = yf.Ticker(ticker).history(start=trade_date, end=end_str)
        bench = yf.Ticker(benchmark).history(start=trade_date, end=end_str)

        if len(stock) < 2 or len(bench) < 2:
            return None, None, None

        actual_days = min(holding_days, len(stock) - 1, len(bench) - 1)
        raw = float(
            (stock["Close"].iloc[actual_days] - stock["Close"].iloc[0])
            / stock["Close"].iloc[0]
        )
        bench_ret = float(
            (bench["Close"].iloc[actual_days] - bench["Close"].iloc[0])
            / bench["Close"].iloc[0]
        )
        alpha = raw - bench_ret
        return raw, alpha, actual_days
    except Exception as exc:
        logger.warning(
            "Could not fetch forward return for %s on %s vs %s: %s",
            ticker,
            trade_date,
            benchmark,
            exc,
        )
        return None, None, None
