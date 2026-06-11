"""Tests for hedge fund scheduler trading-window rules."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from hedge_fund.scheduler import (
    is_crypto_only_watchlist,
    is_crypto_ticker,
    is_market_open,
    next_cycle_time,
)

TZ = ZoneInfo("America/Los_Angeles")


def _dt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ)


@pytest.mark.unit
class TestCryptoTickerDetection:
    def test_detects_common_crypto_pairs(self):
        assert is_crypto_ticker("BTC-USD")
        assert is_crypto_ticker("eth-usd")
        assert is_crypto_ticker("SOL-USDT")

    def test_rejects_equities(self):
        assert not is_crypto_ticker("AAPL")
        assert not is_crypto_ticker("NVDA")

    def test_crypto_only_watchlist(self):
        assert is_crypto_only_watchlist(["BTC-USD", "ETH-USD"])
        assert not is_crypto_only_watchlist(["BTC-USD", "AAPL"])
        assert not is_crypto_only_watchlist([])


@pytest.mark.unit
class TestTradingWindow:
    def test_stock_window_closed_on_weekend(self):
        saturday_noon = _dt(2026, 6, 6, 12)
        assert not is_market_open(saturday_noon)

    def test_stock_window_closed_overnight(self):
        weekday_night = _dt(2026, 6, 9, 2)
        assert not is_market_open(weekday_night)

    def test_stock_window_open_during_hours(self):
        weekday_morning = _dt(2026, 6, 9, 10)
        assert is_market_open(weekday_morning)

    def test_crypto_24_7_open_on_weekend(self):
        saturday_night = _dt(2026, 6, 6, 2)
        assert is_market_open(saturday_night, crypto_24_7=True)

    def test_crypto_24_7_open_overnight(self):
        weekday_night = _dt(2026, 6, 9, 2)
        assert is_market_open(weekday_night, crypto_24_7=True)

    def test_next_cycle_time_crypto_skips_to_interval(self, monkeypatch):
        now = _dt(2026, 6, 6, 2, 15)  # Saturday night
        monkeypatch.setattr("hedge_fund.scheduler.now_local", lambda: now)

        next_run = next_cycle_time(crypto_24_7=True)

        assert next_run > now
        assert next_run.weekday() == 5  # still Saturday — no jump to Monday

    def test_next_cycle_time_stock_skips_weekend(self, monkeypatch):
        now = _dt(2026, 6, 6, 12, 0)  # Saturday noon
        monkeypatch.setattr("hedge_fund.scheduler.now_local", lambda: now)

        next_run = next_cycle_time(crypto_24_7=False)

        assert next_run.weekday() < 5
