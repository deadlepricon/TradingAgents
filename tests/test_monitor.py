"""Tests for the fast intraday monitor (trigger logic, cooldown, baselines)."""

from datetime import datetime, timedelta, timezone

import pytest

from hedge_fund.monitor import Monitor, TickerSnapshot, Trigger

NOW = datetime(2026, 6, 11, 18, 0, tzinfo=timezone.utc)


def make_monitor(**kwargs) -> Monitor:
    defaults = dict(
        price_move_pct=1.0,
        volume_spike_ratio=2.0,
        stop_loss_pct=5.0,
        take_profit_pct=8.0,
        cooldown_minutes=30,
    )
    defaults.update(kwargs)
    return Monitor(**defaults)


@pytest.mark.unit
class TestPriceMoveTrigger:
    def test_no_trigger_without_baseline(self):
        """First sighting establishes a baseline instead of triggering."""
        monitor = make_monitor()
        triggers = monitor.check(
            ["NVDA"], snapshots={"NVDA": TickerSnapshot(price=100.0)}, now=NOW
        )
        assert triggers == []

    def test_triggers_when_price_moves_beyond_threshold(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(
            ["NVDA"], snapshots={"NVDA": TickerSnapshot(price=101.5)}, now=NOW
        )

        assert len(triggers) == 1
        assert triggers[0].ticker == "NVDA"
        assert "price moved" in triggers[0].reason

    def test_triggers_on_downward_move(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(
            ["NVDA"], snapshots={"NVDA": TickerSnapshot(price=98.5)}, now=NOW
        )

        assert [t.ticker for t in triggers] == ["NVDA"]

    def test_no_trigger_for_small_move(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(
            ["NVDA"], snapshots={"NVDA": TickerSnapshot(price=100.5)}, now=NOW
        )

        assert triggers == []


@pytest.mark.unit
class TestVolumeSpikeTrigger:
    def test_triggers_on_volume_spike(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        snap = TickerSnapshot(price=100.1, volume=5000.0, avg_volume=1000.0)
        triggers = monitor.check(["NVDA"], snapshots={"NVDA": snap}, now=NOW)

        assert len(triggers) == 1
        assert "volume spike" in triggers[0].reason

    def test_no_trigger_on_normal_volume(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        snap = TickerSnapshot(price=100.1, volume=1500.0, avg_volume=1000.0)
        assert monitor.check(["NVDA"], snapshots={"NVDA": snap}, now=NOW) == []


@pytest.mark.unit
class TestPositionPnlTrigger:
    def test_stop_loss_alert_on_long_position(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 95.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(
            ["NVDA"],
            positions={"NVDA": {"avg_cost": 100.0}},
            snapshots={"NVDA": TickerSnapshot(price=94.5)},
            now=NOW,
        )

        # 5.5% down from avg cost — stop-loss alert (price-move fires first
        # only if it moved vs baseline; here baseline 95 → 94.5 is -0.53%).
        assert len(triggers) == 1
        assert "stop-loss" in triggers[0].reason

    def test_take_profit_alert_on_short_position(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 91.0}, now=NOW - timedelta(hours=1))

        # Short entered at 100, price now 90.5 → +10.5% gain
        triggers = monitor.check(
            ["NVDA"],
            positions={"NVDA": {"entry_price": 100.0}},
            snapshots={"NVDA": TickerSnapshot(price=90.5)},
            now=NOW,
        )

        assert len(triggers) == 1
        assert "take-profit" in triggers[0].reason

    def test_no_alert_within_pnl_band(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(
            ["NVDA"],
            positions={"NVDA": {"avg_cost": 100.0}},
            snapshots={"NVDA": TickerSnapshot(price=100.5)},
            now=NOW,
        )
        assert triggers == []


@pytest.mark.unit
class TestCooldown:
    def test_no_retrigger_during_cooldown(self):
        monitor = make_monitor(cooldown_minutes=30)
        monitor.record_analysis({"NVDA": 100.0}, now=NOW)

        # Big move 10 minutes later — still inside the cooldown window
        triggers = monitor.check(
            ["NVDA"],
            snapshots={"NVDA": TickerSnapshot(price=105.0)},
            now=NOW + timedelta(minutes=10),
        )
        assert triggers == []

    def test_retriggers_after_cooldown_expires(self):
        monitor = make_monitor(cooldown_minutes=30)
        monitor.record_analysis({"NVDA": 100.0}, now=NOW)

        triggers = monitor.check(
            ["NVDA"],
            snapshots={"NVDA": TickerSnapshot(price=105.0)},
            now=NOW + timedelta(minutes=31),
        )
        assert [t.ticker for t in triggers] == ["NVDA"]

    def test_trigger_itself_starts_cooldown(self):
        monitor = make_monitor(cooldown_minutes=30)
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        first = monitor.check(
            ["NVDA"], snapshots={"NVDA": TickerSnapshot(price=105.0)}, now=NOW
        )
        assert len(first) == 1

        again = monitor.check(
            ["NVDA"],
            snapshots={"NVDA": TickerSnapshot(price=110.0)},
            now=NOW + timedelta(minutes=5),
        )
        assert again == []


@pytest.mark.unit
class TestMultiTicker:
    def test_only_moved_tickers_trigger(self):
        monitor = make_monitor()
        monitor.record_analysis(
            {"NVDA": 100.0, "AAPL": 200.0, "BTC-USD": 50_000.0},
            now=NOW - timedelta(hours=1),
        )

        snapshots = {
            "NVDA": TickerSnapshot(price=103.0),       # +3% → trigger
            "AAPL": TickerSnapshot(price=200.2),       # +0.1% → quiet
            "BTC-USD": TickerSnapshot(price=49_000.0), # -2% → trigger
        }
        triggers = monitor.check(
            ["NVDA", "AAPL", "BTC-USD"], snapshots=snapshots, now=NOW
        )

        assert sorted(t.ticker for t in triggers) == ["BTC-USD", "NVDA"]

    def test_missing_snapshot_is_skipped(self):
        monitor = make_monitor()
        monitor.record_analysis({"NVDA": 100.0}, now=NOW - timedelta(hours=1))

        triggers = monitor.check(["NVDA", "AAPL"], snapshots={}, now=NOW)
        assert triggers == []
