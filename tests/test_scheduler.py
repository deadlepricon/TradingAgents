"""Tests for hedge fund scheduler trading-window rules and the monitor loop."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import hedge_fund.scheduler as scheduler
from hedge_fund.monitor import Trigger
from hedge_fund.scheduler import (
    is_baseline_due,
    is_crypto_only_watchlist,
    is_crypto_ticker,
    is_market_open,
    next_cycle_time,
    next_monitor_time,
    run_scheduler,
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


@pytest.mark.unit
class TestMonitorTicks:
    def test_next_monitor_time_snaps_to_monitor_interval(self, monkeypatch):
        monkeypatch.setattr("hedge_fund.scheduler.MONITOR_INTERVAL_MINUTES", 5)
        now = _dt(2026, 6, 9, 10, 13)  # Tuesday, market open
        monkeypatch.setattr("hedge_fund.scheduler.now_local", lambda: now)

        next_tick = next_monitor_time(crypto_24_7=False)

        assert next_tick == _dt(2026, 6, 9, 10, 15)

    def test_next_monitor_time_crypto_runs_overnight(self, monkeypatch):
        monkeypatch.setattr("hedge_fund.scheduler.MONITOR_INTERVAL_MINUTES", 5)
        now = _dt(2026, 6, 6, 2, 13)  # Saturday night
        monkeypatch.setattr("hedge_fund.scheduler.now_local", lambda: now)

        next_tick = next_monitor_time(crypto_24_7=True)

        assert next_tick == _dt(2026, 6, 6, 2, 15)

    def test_baseline_due_when_never_run(self):
        assert is_baseline_due(None)

    def test_baseline_due_after_interval_elapses(self):
        # Derived from the configured interval so retuning the cadence for a
        # different holding horizon does not silently break this test.
        from hedge_fund.config import CYCLE_INTERVAL_MINUTES

        now = _dt(2026, 6, 9, 11, 0)
        elapsed = timedelta(minutes=CYCLE_INTERVAL_MINUTES + 1)
        not_yet = timedelta(minutes=CYCLE_INTERVAL_MINUTES - 1)
        assert is_baseline_due(now - elapsed, now=now)
        assert not is_baseline_due(now - not_yet, now=now)


@pytest.mark.unit
class TestRunSchedulerFlow:
    @pytest.fixture(autouse=True)
    def _fast_loop(self, monkeypatch):
        """Keep the loop fast: market always open, no real sleeping."""
        monkeypatch.setattr(
            "hedge_fund.scheduler.is_market_open", lambda *a, **k: True
        )
        monkeypatch.setattr(
            "hedge_fund.scheduler.next_monitor_time",
            lambda **k: scheduler.now_local(),
        )
        monkeypatch.setattr(
            "hedge_fund.scheduler.next_cycle_time",
            lambda **k: scheduler.now_local(),
        )

    def _stop_after(self, monkeypatch, n_sleeps: int):
        """Request shutdown after the loop has slept *n_sleeps* times."""
        calls = {"n": 0}

        def fake_sleep(target):
            calls["n"] += 1
            if calls["n"] >= n_sleeps:
                scheduler._shutdown_requested = True

        monkeypatch.setattr("hedge_fund.scheduler._sleep_until", fake_sleep)

    def test_run_once_executes_single_cycle_without_kwargs(self):
        calls = []
        run_scheduler(lambda **kw: calls.append(kw), run_once=True)
        assert calls == [{}]

    def test_first_iteration_runs_baseline_cycle(self, monkeypatch):
        self._stop_after(monkeypatch, 1)
        cycles = []

        run_scheduler(
            lambda **kw: cycles.append(kw),
            monitor_fn=lambda: [Trigger("NVDA", "should not fire on baseline")],
        )

        assert cycles == [{}]  # full-watchlist baseline, no subset kwargs

    def test_trigger_cycle_passes_subset_and_context(self, monkeypatch):
        # Baseline never due → only the monitor path can run cycles
        monkeypatch.setattr(
            "hedge_fund.scheduler.is_baseline_due", lambda *a, **k: False
        )
        self._stop_after(monkeypatch, 1)
        cycles = []

        run_scheduler(
            lambda **kw: cycles.append(kw),
            monitor_fn=lambda: [Trigger("NVDA", "price moved +2.1%")],
        )

        assert cycles == [
            {
                "tickers": ["NVDA"],
                "trigger_context": {"NVDA": "price moved +2.1%"},
            }
        ]

    def test_quiet_monitor_runs_no_cycle(self, monkeypatch):
        monkeypatch.setattr(
            "hedge_fund.scheduler.is_baseline_due", lambda *a, **k: False
        )
        self._stop_after(monkeypatch, 1)
        cycles = []

        run_scheduler(lambda **kw: cycles.append(kw), monitor_fn=lambda: [])

        assert cycles == []
