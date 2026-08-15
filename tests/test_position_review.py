"""Tests for the cheap between-baseline position review.

This loop can close real positions, so its refusal paths matter more than its
happy path. It must never exit on price pain, on a vague claim, on a failed
LLM call, or on a citation that matches nothing registered at entry.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from hedge_fund.position_review import (
    PositionVerdict,
    review_open_positions,
    review_position,
)
from hedge_fund.trade_rules import PositionPlan

_CONDITIONS = [
    "Daily close below the 20 SMA at $178.40",
    "Q3 guidance cut at the 2026-08-20 print",
]


def _plan(side="long", conditions=None):
    return PositionPlan(
        entry_reason="Breakout.",
        rules="",
        stop_loss=175.0,
        take_profit=201.0,
        rating_at_entry="Buy",
        opened_at="2026-08-10T00:00:00+00:00",
        entry_price=185.0,
        side=side,
        invalidation_conditions=list(_CONDITIONS if conditions is None else conditions),
        thesis_at_entry="Trend intact.",
    )


def _llm(verdict):
    """LLM whose structured binding returns *verdict* (or raises if it's an Exception)."""
    structured = MagicMock()
    if isinstance(verdict, Exception):
        structured.invoke.side_effect = verdict
    else:
        structured.invoke.return_value = verdict
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm


def _review(verdict, plan=None):
    return review_position(
        _llm(verdict),
        ticker="NVDA",
        plan=plan or _plan(),
        current_price=180.0,
        unrealized_pct=-2.7,
    )


@pytest.mark.unit
class TestReviewPosition:
    def test_holds_when_nothing_fired(self):
        outcome = _review(
            PositionVerdict(invalidation_fired=False, reasoning="Nothing changed.")
        )
        assert outcome.should_exit is False
        assert outcome.condition is None

    def test_exits_on_a_genuinely_fired_condition(self):
        outcome = _review(
            PositionVerdict(
                invalidation_fired=True,
                condition_cited="Q3 guidance cut at the 2026-08-20 print",
                reasoning="Guidance was cut this morning.",
            )
        )
        assert outcome.should_exit is True
        assert outcome.condition == "Q3 guidance cut at the 2026-08-20 print"

    def test_paraphrased_citation_still_matches(self):
        outcome = _review(
            PositionVerdict(
                invalidation_fired=True,
                condition_cited="Q3 guidance was cut at the 2026-08-20 print",
                reasoning="Cut confirmed.",
            )
        )
        assert outcome.should_exit is True

    def test_claimed_invalidation_with_no_matching_condition_holds(self):
        """The model saying 'invalidated' is not enough on its own."""
        outcome = _review(
            PositionVerdict(
                invalidation_fired=True,
                condition_cited="the thesis no longer holds",
                reasoning="Feels wrong.",
            )
        )
        assert outcome.should_exit is False
        assert "not backed by a registered condition" in outcome.reasoning

    def test_price_pain_cannot_trigger_an_exit(self):
        outcome = _review(
            PositionVerdict(
                invalidation_fired=True,
                condition_cited="position is down 3% since entry",
                reasoning="Losing money.",
            )
        )
        assert outcome.should_exit is False

    def test_position_without_registered_conditions_is_not_reviewed(self):
        """No conditions means exit-only, so the call would be wasted."""
        llm = _llm(PositionVerdict(invalidation_fired=True, reasoning="x"))
        assert _review(
            PositionVerdict(invalidation_fired=True, reasoning="x"),
            plan=_plan(conditions=[]),
        ) is None
        llm.with_structured_output.assert_not_called()

    def test_llm_failure_never_closes_a_position(self):
        assert _review(RuntimeError("provider down")) is None

    def test_unusable_verdict_never_closes_a_position(self):
        assert _review("not a verdict object") is None

    def test_prompt_forbids_exiting_on_discomfort(self):
        llm = _llm(PositionVerdict(invalidation_fired=False, reasoning="ok"))
        review_position(
            llm, ticker="NVDA", plan=_plan(),
            current_price=180.0, unrealized_pct=-2.7,
        )
        prompt = llm.with_structured_output.return_value.invoke.call_args[0][0]
        assert "Uncertainty means false" in prompt
        assert "most expensive habit" in prompt
        assert "Q3 guidance cut at the 2026-08-20 print" in prompt


@pytest.mark.unit
class TestReviewOpenPositions:
    def test_reviews_both_sides_of_the_book(self):
        llm = _llm(PositionVerdict(invalidation_fired=False, reasoning="fine"))
        outcomes = review_open_positions(
            llm,
            {"NVDA": {"plan": _plan("long").to_dict(), "current_price": 180.0}},
            {"TSLA": {"plan": _plan("short").to_dict(), "current_price": 300.0}},
        )
        assert {o.ticker for o in outcomes} == {"NVDA", "TSLA"}
        assert {o.side for o in outcomes} == {"long", "short"}

    def test_skips_unprotected_positions(self):
        llm = _llm(PositionVerdict(invalidation_fired=False, reasoning="fine"))
        outcomes = review_open_positions(
            llm, {"NVDA": {"plan": None, "current_price": 180.0}}, {}
        )
        assert outcomes == []

    def test_empty_book_costs_nothing(self):
        llm = _llm(PositionVerdict(invalidation_fired=False, reasoning="fine"))
        assert review_open_positions(llm, {}, {}) == []
        llm.with_structured_output.assert_not_called()


@pytest.mark.unit
class TestReviewScheduling:
    def test_review_is_due_when_never_run(self):
        from hedge_fund.scheduler import is_position_review_due

        assert is_position_review_due(None) is True

    def test_review_respects_the_interval(self):
        from datetime import timedelta

        from hedge_fund.scheduler import is_position_review_due, now_local
        from hedge_fund.config import POSITION_REVIEW_INTERVAL_MINUTES

        now = now_local()
        just_ran = now - timedelta(minutes=POSITION_REVIEW_INTERVAL_MINUTES - 1)
        long_ago = now - timedelta(minutes=POSITION_REVIEW_INTERVAL_MINUTES + 1)
        assert is_position_review_due(just_ran, now) is False
        assert is_position_review_due(long_ago, now) is True

    def test_baseline_interval_is_sized_to_the_swing_horizon(self):
        """Hourly full re-analysis is oversampling for a 3-10 day hold."""
        from hedge_fund.config import (
            CYCLE_INTERVAL_MINUTES,
            POSITION_REVIEW_INTERVAL_MINUTES,
        )

        assert CYCLE_INTERVAL_MINUTES > POSITION_REVIEW_INTERVAL_MINUTES
        assert CYCLE_INTERVAL_MINUTES >= 300
