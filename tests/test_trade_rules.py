"""Tests for position trade rules (stop-loss / take-profit)."""

import pytest

from hedge_fund.trade_rules import (
    PositionPlan,
    build_position_plan,
    check_plan_exit,
    rebase_plan,
)


@pytest.mark.unit
class TestBuildPositionPlan:
    def test_long_defaults_from_config(self):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=100_000.0,
            thesis="Rating: Buy",
        )
        assert plan.side == "long"
        assert plan.stop_loss == pytest.approx(95_000.0)
        assert plan.take_profit == pytest.approx(115_000.0)
        assert "Close long when price <= stop" in plan.rules

    def test_short_defaults_from_config(self):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="short",
            entry_price=60_000.0,
        )
        assert plan.stop_loss == pytest.approx(63_000.0)
        assert plan.take_profit == pytest.approx(51_000.0)

    def test_parses_explicit_levels_from_trader_plan(self):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=60_000.0,
            trader_plan="Stop loss at $57,000. Target $65,000.",
            thesis="Rating: Hold — wait for bounce.",
        )
        assert plan.stop_loss == pytest.approx(57_000.0)
        assert plan.take_profit == pytest.approx(65_000.0)


@pytest.mark.unit
class TestCheckPlanExit:
    def test_long_stop_loss(self):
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
        assert check_plan_exit(56_999.0, plan) == "stop_loss"
        assert check_plan_exit(60_000.0, plan) is None

    def test_long_take_profit(self):
        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=57_000.0,
            take_profit=65_000.0,
            rating_at_entry="Buy",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="long",
        )
        assert check_plan_exit(65_000.0, plan) == "take_profit"

    def test_short_stop_loss(self):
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
        assert check_plan_exit(63_001.0, plan) == "stop_loss"
        assert check_plan_exit(51_000.0, plan) == "take_profit"


@pytest.mark.unit
class TestRebasePlan:
    def test_rebase_long_to_new_avg(self):
        plan = build_position_plan(
            ticker="BTC-USD",
            side="long",
            entry_price=60_000.0,
            rating="Buy",
            entry_reason="initial",
        )
        rebased = rebase_plan(plan, 65_000.0)
        assert rebased.entry_price == pytest.approx(65_000.0)
        assert rebased.stop_loss == pytest.approx(61_750.0)
        assert rebased.take_profit == pytest.approx(74_750.0)
        assert rebased.rating_at_entry == "Buy"
        assert rebased.opened_at == plan.opened_at
        assert rebased.entry_reason == "initial"
