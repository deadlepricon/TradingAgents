"""Tests for discretionary exits gated on pre-registered invalidation.

The desk may now close a protected position early — but only against a
specific condition it wrote down at entry. These tests pin the guard, because
the failure mode it prevents ("the thesis is invalidated" as a universal
escape hatch for any uncomfortable position) is both easy for a model to
reach for and expensive every single time.
"""

from __future__ import annotations

import pytest

from hedge_fund.manager import HedgeFundManager, ManagerDecision, Order
from hedge_fund.trade_rules import (
    PositionPlan,
    build_position_plan,
    match_invalidation,
    parse_invalidation_conditions,
    rebase_plan,
)

_CONDITIONS = [
    "Daily close below the 20 SMA at $178.40",
    "Q3 guidance cut at the 2026-08-20 print",
    "Supply agreement unsigned by 2026-09-30",
]


def _plan(side="long", conditions=None):
    return PositionPlan(
        entry_reason="Breakout above the 50 SMA.",
        rules="",
        stop_loss=175.0 if side == "long" else 195.0,
        take_profit=201.0 if side == "long" else 160.0,
        rating_at_entry="Buy",
        opened_at="2026-08-10T00:00:00+00:00",
        entry_price=185.0,
        side=side,
        invalidation_conditions=list(_CONDITIONS if conditions is None else conditions),
        thesis_at_entry="Trend intact.",
    )


@pytest.mark.unit
class TestMatchInvalidation:
    def test_exact_quote_matches(self):
        assert match_invalidation(_CONDITIONS[1], _CONDITIONS) == _CONDITIONS[1]

    def test_honest_paraphrase_matches(self):
        cited = "Q3 guidance was cut at the 2026-08-20 print"
        assert match_invalidation(cited, _CONDITIONS) == _CONDITIONS[1]

    def test_generic_claim_of_invalidation_is_refused(self):
        """The whole point of the guard."""
        for cited in (
            "the thesis is invalidated",
            "thesis no longer holds",
            "conditions have changed",
            "sentiment turned against us",
        ):
            assert match_invalidation(cited, _CONDITIONS) is None

    def test_price_pain_does_not_match_a_condition(self):
        assert match_invalidation(
            "the position is down 6% and still falling", _CONDITIONS
        ) is None

    def test_no_citation_is_refused(self):
        assert match_invalidation(None, _CONDITIONS) is None
        assert match_invalidation("", _CONDITIONS) is None
        assert match_invalidation("   ", _CONDITIONS) is None

    def test_nothing_matches_when_no_conditions_were_registered(self):
        assert match_invalidation(_CONDITIONS[0], []) is None
        assert match_invalidation(_CONDITIONS[0], None) is None

    def test_stopwords_alone_cannot_carry_a_match(self):
        assert match_invalidation("the of and to be", _CONDITIONS) is None


@pytest.mark.unit
class TestPlanPersistence:
    def test_conditions_are_parsed_from_agent_markdown(self):
        md = (
            "**Rating**: Buy\n\n**Stop Loss**: 175.4\n\n"
            "**Invalidation Conditions**:\n"
            "- Daily close below the 20 SMA at $178.40\n"
            "- Q3 guidance cut at the 2026-08-20 print\n"
        )
        assert parse_invalidation_conditions(md) == [
            "Daily close below the 20 SMA at $178.40",
            "Q3 guidance cut at the 2026-08-20 print",
        ]

    def test_absent_block_parses_to_empty(self):
        assert parse_invalidation_conditions("**Rating**: Hold") == []

    def test_build_position_plan_pins_conditions_from_the_thesis(self):
        plan = build_position_plan(
            ticker="NVDA", side="long", entry_price=185.0, rating="Buy",
            thesis=(
                "**Rating**: Buy\n\n**Invalidation Conditions**:\n"
                "- Q3 guidance cut at the 2026-08-20 print\n"
            ),
        )
        assert plan.invalidation_conditions == [
            "Q3 guidance cut at the 2026-08-20 print"
        ]
        assert "Early sell is permitted only" in plan.rules

    def test_plan_without_conditions_forbids_discretionary_exit_in_its_rules(self):
        plan = build_position_plan(
            ticker="NVDA", side="long", entry_price=185.0, thesis="**Rating**: Hold"
        )
        assert plan.invalidation_conditions == []
        assert "no discretionary sell is permitted at all" in plan.rules

    def test_conditions_survive_a_round_trip_through_json(self):
        plan = _plan()
        assert PositionPlan.from_dict(plan.to_dict()).invalidation_conditions == _CONDITIONS

    def test_legacy_plan_without_conditions_loads_as_exit_only(self):
        legacy = {
            "entry_reason": "old", "rules": "", "stop_loss": 1.0,
            "take_profit": 2.0, "rating_at_entry": "Buy",
            "opened_at": "", "entry_price": 1.5, "side": "long",
        }
        assert PositionPlan.from_dict(legacy).invalidation_conditions == []

    def test_scale_in_carries_conditions_forward(self):
        """A scale-in re-prices levels; it does not re-litigate the thesis."""
        rebased = rebase_plan(_plan(), 190.0)
        assert rebased.invalidation_conditions == _CONDITIONS
        assert rebased.thesis_at_entry == "Trend intact."


def _snapshot(side="long", conditions=None):
    plan = _plan(side=side, conditions=conditions).to_dict()
    base = {
        "total_value": 100_000.0,
        "cash": 50_000.0,
        "realized_pnl": 0.0,
        "positions": {},
        "short_positions": {},
        "total_short_liability": 0.0,
    }
    if side == "long":
        base["positions"] = {
            "NVDA": {"shares": 50.0, "avg_cost": 185.0,
                     "market_value": 9_000.0, "plan": plan}
        }
    else:
        base["short_positions"] = {
            "NVDA": {"shares": 50.0, "entry_price": 185.0,
                     "liability": 9_000.0, "plan": plan}
        }
        base["total_short_liability"] = 9_000.0
    return base


def _decide(order: Order, snapshot: dict) -> Order:
    manager = HedgeFundManager.__new__(HedgeFundManager)
    decision = ManagerDecision(
        orders=[order], overall_thesis="t", market_outlook="o"
    )
    return manager._apply_risk_rules(decision, snapshot).orders[0]


@pytest.mark.unit
class TestManagerExitGate:
    def test_valid_citation_permits_the_sell(self):
        result = _decide(
            Order(
                ticker="NVDA", action="sell",
                reasoning="Guidance was cut.",
                invalidation_cited="Q3 guidance cut at the 2026-08-20 print",
            ),
            _snapshot("long"),
        )
        assert result.action == "sell"
        assert "Invalidation fired" in result.reasoning

    def test_valid_citation_permits_the_cover(self):
        result = _decide(
            Order(
                ticker="NVDA", action="cover",
                reasoning="Guidance cut.",
                invalidation_cited="Q3 guidance was cut at the 2026-08-20 print",
            ),
            _snapshot("short"),
        )
        assert result.action == "cover"
        assert "Invalidation fired" in result.reasoning

    def test_generic_claim_is_converted_to_hold(self):
        result = _decide(
            Order(
                ticker="NVDA", action="sell",
                reasoning="Thesis broken.",
                invalidation_cited="the thesis is invalidated",
            ),
            _snapshot("long"),
        )
        assert result.action == "hold"
        assert "does not match any condition" in result.reasoning

    def test_missing_citation_is_converted_to_hold(self):
        result = _decide(
            Order(ticker="NVDA", action="sell", reasoning="Feels wrong."),
            _snapshot("long"),
        )
        assert result.action == "hold"
        assert "no invalidation condition was cited" in result.reasoning

    def test_price_pain_cannot_close_a_position(self):
        """The single most expensive mistake available to a discretionary manager."""
        result = _decide(
            Order(
                ticker="NVDA", action="sell",
                reasoning="Down 6%, cutting the loss.",
                invalidation_cited="position is down 6% since entry",
            ),
            _snapshot("long"),
        )
        assert result.action == "hold"

    def test_position_with_no_registered_conditions_cannot_be_closed(self):
        result = _decide(
            Order(
                ticker="NVDA", action="sell",
                reasoning="Guidance cut.",
                invalidation_cited="Q3 guidance cut at the 2026-08-20 print",
            ),
            _snapshot("long", conditions=[]),
        )
        assert result.action == "hold"
        assert "no invalidation conditions were registered" in result.reasoning

    def test_unprotected_position_is_unaffected_by_the_gate(self):
        snapshot = {
            "total_value": 100_000.0, "cash": 50_000.0,
            "positions": {
                "NVDA": {"shares": 50.0, "avg_cost": 185.0,
                         "market_value": 9_000.0, "plan": None}
            },
            "short_positions": {}, "total_short_liability": 0.0,
        }
        result = _decide(
            Order(ticker="NVDA", action="sell", reasoning="Taking profit."),
            snapshot,
        )
        assert result.action == "sell"


@pytest.mark.unit
class TestManagerPromptSurfacesConditions:
    def test_prompt_lists_the_registered_conditions(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        prompt = manager._build_prompt(
            _snapshot("long"),
            {"NVDA": {"rating": "Hold", "thesis": "t"}},
            "2026-08-14",
        )
        assert "Early sell permitted ONLY if one of these has actually occurred" in prompt
        assert "Q3 guidance cut at the 2026-08-20 print" in prompt
        assert "Price moving against the position is NOT invalidation" in prompt

    def test_prompt_says_when_no_conditions_exist(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        prompt = manager._build_prompt(
            _snapshot("long", conditions=[]),
            {"NVDA": {"rating": "Hold", "thesis": "t"}},
            "2026-08-14",
        )
        assert "No invalidation conditions registered" in prompt
