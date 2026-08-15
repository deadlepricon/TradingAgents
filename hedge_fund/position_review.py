"""Cheap between-baseline review of open positions.

At a 3-10 day holding horizon the full multi-agent pipeline is the wrong tool
for "is this position still valid?". Re-running three analysts, a PM draft, a
red team, and a final decision every hour mostly re-derives an unchanged view
of an unchanged daily-bar setup.

This asks the only question that can actually change what the desk does
between baselines: has one of the invalidation conditions registered when the
position was opened actually occurred? One LLM call per open position, no
tools, no analyst stack.

It cannot open positions and it cannot size anything. Its only possible
outputs are "leave it alone" and "a registered condition fired, close it" —
and the second still goes through the same code-level guard as any other
discretionary exit, so this loop cannot invent grounds for an exit that were
not written down at entry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from tradingagents.agents.utils.structured import bind_structured

from hedge_fund.trade_rules import PositionPlan, match_invalidation

logger = logging.getLogger(__name__)


class PositionVerdict(BaseModel):
    """Whether a registered invalidation condition has actually fired."""

    invalidation_fired: bool = Field(
        description=(
            "True ONLY if one of the listed invalidation conditions has "
            "actually occurred. Price moving against the position is not "
            "invalidation — the stop-loss handles that. When in doubt, false."
        ),
    )
    condition_cited: Optional[str] = Field(
        default=None,
        description=(
            "When invalidation_fired is true, quote the specific listed "
            "condition that occurred. Null otherwise."
        ),
    )
    reasoning: str = Field(
        description="One or two sentences. What changed, or why nothing has.",
    )


@dataclass
class ReviewOutcome:
    """Result of reviewing one open position."""

    ticker: str
    side: Literal["long", "short"]
    should_exit: bool
    condition: Optional[str]
    reasoning: str


_PROMPT = """You are reviewing an open {side} position in {ticker} that the desk already holds.
This is a maintenance check between full analyses, not a fresh recommendation.

**Position**
- Opened at {entry_price} on {opened_at}, currently {current_price} ({unrealized})
- Automatic exits already in place: stop {stop_loss}, target {take_profit}
- Original thesis: {thesis}

**Invalidation conditions registered when this position was opened**
{conditions}

**What has happened since**
{recent_context}

**Your only question**: has one of the listed conditions above actually occurred?

Not "is the thesis weaker". Not "am I less confident". Not "has price moved against us" — the
stop-loss exists precisely to handle that, and closing early because a position is uncomfortable
is the most expensive habit available to this desk.

Answer true only if you can point at a specific listed condition and say it has happened. If you
cannot, answer false and the position stays open. Uncertainty means false."""


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"${value:,.2f}" if abs(value) >= 1 else f"${value:.4f}"


def review_position(
    llm,
    *,
    ticker: str,
    plan: PositionPlan,
    current_price: Optional[float],
    unrealized_pct: Optional[float],
    recent_context: str = "",
) -> Optional[ReviewOutcome]:
    """Check one open position against its registered invalidation conditions.

    Returns ``None`` when there is nothing to ask — a position with no
    registered conditions can only exit at its stop or target, so spending a
    call on it would be pointless.
    """
    if not plan.invalidation_conditions:
        return None

    prompt = _PROMPT.format(
        side=plan.side,
        ticker=ticker,
        entry_price=_fmt(plan.entry_price),
        opened_at=plan.opened_at or "unknown",
        current_price=_fmt(current_price),
        unrealized=(
            f"{unrealized_pct:+.2f}%" if unrealized_pct is not None else "P&L unknown"
        ),
        stop_loss=_fmt(plan.stop_loss),
        take_profit=_fmt(plan.take_profit),
        thesis=plan.thesis_at_entry or plan.entry_reason or "(not recorded)",
        conditions="\n".join(
            f"{i + 1}. {c}" for i, c in enumerate(plan.invalidation_conditions)
        ),
        recent_context=recent_context or "(no new information supplied this tick)",
    )

    structured = bind_structured(llm, PositionVerdict, "Position Review")
    try:
        verdict = structured.invoke(prompt) if structured is not None else None
    except Exception as exc:  # noqa: BLE001 — a failed review must not exit a position
        logger.warning("Position review failed for %s: %s", ticker, exc)
        return None

    if not isinstance(verdict, PositionVerdict):
        logger.warning("Position review for %s returned no usable verdict", ticker)
        return None

    if not verdict.invalidation_fired:
        return ReviewOutcome(
            ticker=ticker, side=plan.side, should_exit=False,
            condition=None, reasoning=verdict.reasoning,
        )

    # Same guard as any other discretionary exit: the citation has to match
    # something actually registered at entry.
    matched = match_invalidation(
        verdict.condition_cited, plan.invalidation_conditions
    )
    if matched is None:
        logger.info(
            "Position review for %s claimed invalidation but cited %r, which "
            "matches no registered condition — holding.",
            ticker, verdict.condition_cited,
        )
        return ReviewOutcome(
            ticker=ticker, side=plan.side, should_exit=False, condition=None,
            reasoning=(
                f"Claimed invalidation was not backed by a registered "
                f"condition: {verdict.reasoning}"
            ),
        )

    return ReviewOutcome(
        ticker=ticker, side=plan.side, should_exit=True,
        condition=matched, reasoning=verdict.reasoning,
    )


def review_open_positions(
    llm,
    positions: Dict[str, dict],
    short_positions: Dict[str, dict],
    prices: Optional[Dict[str, float]] = None,
) -> List[ReviewOutcome]:
    """Review every open position that has registered invalidation conditions."""
    prices = prices or {}
    outcomes: List[ReviewOutcome] = []

    for side_map, side in ((positions, "long"), (short_positions, "short")):
        for ticker, snap in (side_map or {}).items():
            plan_data = snap.get("plan")
            if not plan_data:
                continue
            plan = (
                plan_data
                if isinstance(plan_data, PositionPlan)
                else PositionPlan.from_dict(plan_data)
            )
            outcome = review_position(
                llm,
                ticker=ticker,
                plan=plan,
                current_price=snap.get("current_price") or prices.get(ticker),
                unrealized_pct=snap.get("unrealized_pct"),
            )
            if outcome is not None:
                outcomes.append(outcome)

    return outcomes
