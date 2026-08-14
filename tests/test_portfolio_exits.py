"""Tests for portfolio stop-loss / take-profit enforcement."""

import math

import pytest

from hedge_fund.portfolio import Portfolio
from hedge_fund.trade_rules import build_position_plan


@pytest.fixture
def temp_portfolio(tmp_path):
    return Portfolio(
        path=tmp_path / "portfolio.json",
        trades_path=tmp_path / "trades.jsonl",
    )


@pytest.mark.unit
class TestPortfolioProtectedExits:
    def test_discretionary_sell_blocked_when_plan_exists(self, temp_portfolio):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=60_000.0,
            entry_reason="Test entry",
        )
        temp_portfolio.buy("BTC-USD", 0.1, 60_000.0, plan=plan)
        assert temp_portfolio.sell("BTC-USD", 59_000.0) is False
        assert "BTC-USD" in temp_portfolio.positions

    def test_forced_sell_on_stop_loss(self, temp_portfolio):
        from hedge_fund.trade_rules import PositionPlan

        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=57_000.0,
            take_profit=65_000.0,
            rating_at_entry="Hold",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="long",
        )
        temp_portfolio.buy("BTC-USD", 0.1, 60_000.0, plan=plan)
        exits = temp_portfolio.enforce_exits(prices={"BTC-USD": 56_000.0})
        assert len(exits) == 1
        assert exits[0].reason == "stop_loss"
        assert "BTC-USD" not in temp_portfolio.positions

    def test_forced_cover_on_short_take_profit(self, temp_portfolio):
        from hedge_fund.trade_rules import PositionPlan

        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=63_000.0,
            take_profit=51_000.0,
            rating_at_entry="Sell",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="short",
        )
        temp_portfolio.short("BTC-USD", 0.1, 60_000.0, plan=plan)
        exits = temp_portfolio.enforce_exits(prices={"BTC-USD": 50_000.0})
        assert len(exits) == 1
        assert exits[0].reason == "take_profit"
        assert "BTC-USD" not in temp_portfolio.short_positions

    def test_legacy_position_gets_default_plan_on_enforce(self, temp_portfolio):
        from hedge_fund.portfolio import Position

        temp_portfolio.positions["BTC-USD"] = Position(
            ticker="BTC-USD",
            shares=0.1,
            avg_cost=60_000.0,
            entry_date="2026-06-05",
            plan=None,
        )
        temp_portfolio.cash -= 6_000.0
        # Price above default 5% stop — no exit
        exits = temp_portfolio.enforce_exits(prices={"BTC-USD": 58_000.0})
        assert exits == []
        assert temp_portfolio.positions["BTC-USD"].plan is not None
        # Price hits default 5% stop at 57_000
        exits = temp_portfolio.enforce_exits(prices={"BTC-USD": 56_999.0})
        assert len(exits) == 1

    def test_snapshot_includes_plan(self, temp_portfolio):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=60_000.0,
        )
        temp_portfolio.buy("BTC-USD", 0.1, 60_000.0, plan=plan)
        snap = temp_portfolio.snapshot(prices={"BTC-USD": 61_000.0})
        assert snap["positions"]["BTC-USD"]["plan"] is not None
        assert snap["positions"]["BTC-USD"]["plan"]["stop_loss"] > 0

    def test_nan_batch_price_falls_back_to_per_ticker_fetch(self, temp_portfolio, monkeypatch):
        temp_portfolio.buy("NVDA", 1.0, 200.0)

        def fake_get_price(ticker: str):
            return 210.0 if ticker == "NVDA" else None

        monkeypatch.setattr(temp_portfolio, "get_price", fake_get_price)
        snap = temp_portfolio.snapshot(prices={"NVDA": float("nan")})
        assert snap["positions"]["NVDA"]["current_price"] == 210.0
        assert math.isfinite(snap["positions"]["NVDA"]["market_value"])
        assert math.isfinite(snap["total_value"])


@pytest.mark.unit
class TestScaleInPlanUpdate:
    def test_buy_scale_in_rebases_plan_to_avg_cost(self, temp_portfolio):
        plan1 = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=60_000.0,
        )
        filled = temp_portfolio.buy("BTC-USD", 0.1, 60_000.0, plan=plan1)
        assert filled == pytest.approx(0.1)

        plan2 = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=70_000.0,
        )
        filled = temp_portfolio.buy("BTC-USD", 0.1, 70_000.0, plan=plan2)
        assert filled == pytest.approx(0.1)

        pos = temp_portfolio.positions["BTC-USD"]
        assert pos.avg_cost == pytest.approx(65_000.0)
        assert pos.plan is not None
        assert pos.plan.entry_price == pytest.approx(65_000.0)
        # Default 5% stop / 15% TP off the blended average
        assert pos.plan.stop_loss == pytest.approx(61_750.0)
        assert pos.plan.take_profit == pytest.approx(74_750.0)

    def test_short_scale_in_rebases_plan(self, temp_portfolio):
        plan1 = build_position_plan(
            ticker="BTC-USD",
            side="short",
            entry_price=60_000.0,
        )
        temp_portfolio.short("BTC-USD", 0.1, 60_000.0, plan=plan1)
        temp_portfolio.short("BTC-USD", 0.1, 50_000.0)
        pos = temp_portfolio.short_positions["BTC-USD"]
        assert pos.entry_price == pytest.approx(55_000.0)
        assert pos.plan.entry_price == pytest.approx(55_000.0)
        assert pos.plan.stop_loss == pytest.approx(57_750.0)


@pytest.mark.unit
class TestGrossShortAndCoverCash:
    def test_gross_short_cap_rejects_beyond_limit(self, temp_portfolio, monkeypatch):
        monkeypatch.setattr("hedge_fund.portfolio.MAX_GROSS_SHORT_PCT", 0.25)
        # 25% of $100k = $25k — first short OK
        filled = temp_portfolio.short("AAA", 250.0, 100.0, prices={"AAA": 100.0})
        assert filled == pytest.approx(250.0)
        # Second short would push gross above 25%
        filled = temp_portfolio.short("BBB", 250.0, 100.0, prices={"AAA": 100.0, "BBB": 100.0})
        assert filled is None
        assert "BBB" not in temp_portfolio.short_positions

    def test_cover_rejects_when_cash_insufficient(self, temp_portfolio):
        from hedge_fund.trade_rules import PositionPlan

        # Open unprotected short (no plan) so discretionary cover is allowed
        temp_portfolio.short_positions.clear()
        temp_portfolio.cash = 100_000.0
        from hedge_fund.portfolio import ShortPosition

        temp_portfolio.short_positions["BTC-USD"] = ShortPosition(
            ticker="BTC-USD",
            shares=1.0,
            entry_price=60_000.0,
            entry_date="2026-06-05",
            plan=None,
        )
        temp_portfolio.cash = 1_000.0  # not enough to cover at 60k
        assert temp_portfolio.cover("BTC-USD", 60_000.0) is False
        assert "BTC-USD" in temp_portfolio.short_positions

    def test_forced_cover_allowed_with_insufficient_cash(self, temp_portfolio):
        from hedge_fund.portfolio import ShortPosition
        from hedge_fund.trade_rules import PositionPlan

        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=63_000.0,
            take_profit=51_000.0,
            rating_at_entry="Sell",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="short",
        )
        temp_portfolio.short_positions["BTC-USD"] = ShortPosition(
            ticker="BTC-USD",
            shares=1.0,
            entry_price=60_000.0,
            entry_date="2026-06-05",
            plan=plan,
        )
        temp_portfolio.cash = 1_000.0
        assert temp_portfolio.cover("BTC-USD", 63_000.0, forced=True, exit_reason="stop_loss")
        assert "BTC-USD" not in temp_portfolio.short_positions
        assert temp_portfolio.cash < 0

    def test_partial_buy_returns_filled_shares(self, temp_portfolio):
        temp_portfolio.cash = 5_000.0
        filled = temp_portfolio.buy("BTC-USD", 1.0, 10_000.0)
        assert filled == pytest.approx(0.5)
        assert temp_portfolio.cash == pytest.approx(0.0)
