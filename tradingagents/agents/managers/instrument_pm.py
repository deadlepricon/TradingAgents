"""Instrument Portfolio Manager — one owner for the view on one instrument.

Replaces the Research Manager -> Trader -> Portfolio Manager chain. Those
three converted the same evidence into a rating three times in sequence, each
pass reading a lossier summary of the one before, and the middle link owned
the stop level while being the only agent with no market data.

Runs twice per instrument, either side of the red team:

* ``draft``  — read the analyst reports and the desk context, commit to a
  rating and levels.
* ``final``  — read the red team's attack on that draft and either hold the
  line or revise. Holding the line is a legitimate outcome; the prompt says
  so, because an agent that always concedes to criticism is as useless as one
  that never does.
"""

from __future__ import annotations

import functools

from tradingagents.agents.schemas import InstrumentDecision, render_instrument_decision
from tradingagents.agents.utils.agent_utils import (
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_language_instruction,
    get_ticker_brief_from_state,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)

_RATING_SCALE = """**Rating scale** (use exactly one):
- **Buy**: strong conviction; open or add
- **Overweight**: constructive; increase exposure gradually
- **Hold**: balanced evidence; maintain, do not act
- **Underweight**: cautious; trim exposure
- **Sell**: strong conviction against; exit or avoid

Commit to a side when the evidence supports one. Reserve Hold for genuinely
balanced evidence, not as a way to avoid being wrong."""


def _reports_block(state) -> str:
    """Assemble the analyst package.

    ``catalyst_report`` is the merged news + fundamentals agent; the older
    split keys are still read so a state built by an older graph, a test, or a
    replayed checkpoint renders rather than silently dropping content.
    """
    sections = [
        ("Market / technical (price structure, regime, levels)", state.get("market_report")),
        ("Catalysts (events, news, macro, fundamental condition)", state.get("catalyst_report")),
        ("Sentiment", state.get("sentiment_report")),
    ]
    if not state.get("catalyst_report"):
        sections.insert(1, ("News", state.get("news_report")))
        sections.insert(2, ("Fundamentals", state.get("fundamentals_report")))
    return "\n\n".join(
        f"## {label}\n{content or '(unavailable)'}" for label, content in sections
    )


def create_instrument_pm(llm, phase: str = "draft"):
    """Build the instrument PM node for ``draft`` or ``final`` phase."""
    structured_llm = bind_structured(llm, InstrumentDecision, f"Instrument PM ({phase})")

    def instrument_pm_node(state, phase: str) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)
        reports = _reports_block(state)

        if phase == "draft":
            prompt = f"""You are the portfolio manager for this instrument. You own the whole call: the
directional rating, the levels that will govern the trade, and the risk framing. There is no
separate trader downstream to fill in the numbers — a rating without a workable stop is not a
decision.

{instrument_context}{ticker_brief}

{_RATING_SCALE}

**On levels.** Derive entry, stop, and target from the verified price structure in the desk
context, which is computed from OHLCV data rather than written by a model. Where an analyst report
disagrees with those figures, the computed figures win. Size the stop against ATR — inside one ATR
it will be taken out by ordinary noise long before a multi-day thesis resolves. If no usable
volatility figure exists, leave the levels null; downstream defaults are safer than invented ones.

**On invalidation conditions.** Write two to four statements that would prove this thesis wrong.
They are load-bearing: once the position is open they become the *only* grounds on which the desk
may close it early, so a vague condition means the position can never be exited on judgement, and
a sloppy one means it can be exited on almost anything.

Each must be checkable at a future cycle by someone who was not present now — a level, a date, an
event, a reported number. "Daily close below the 20 SMA at $178.40." "Q3 guidance cut at the
2026-08-20 print." "The supply agreement is unsigned by 2026-09-30."

Never write price moving against the position as an invalidation condition. That is what the stop
is for, and duplicating it here would license exiting on discomfort.

**Analyst package**

{reports}

Write the decision. Name the two or three facts actually doing the work, not every fact you were
given.{get_brevity_instruction()}{get_language_instruction()}"""
        else:
            critique = state.get("red_team_critique", "")
            draft = state.get("draft_decision", "")
            prompt = f"""You are the portfolio manager for this instrument. You wrote the draft decision
below, and a red team has attacked it. Produce the final decision.

{instrument_context}{ticker_brief}

{_RATING_SCALE}

**Your draft decision**

{draft}

**Red team critique**

{critique or '(no critique produced)'}

**How to respond.** Weigh the critique on its merits. Where it identifies a real hole — an
unsupported claim, a risk you did not price, a level that contradicts the verified data — change
the decision: adjust the rating, the sizing, or the levels. Where it is weak, overstated, or
argues against the direction rather than the reasoning, hold your position and say briefly why.

Conceding to every objection is as much a failure as ignoring all of them. What matters is whether
the specific objection is correct.

**If the desk context shows an open position**, check each invalidation condition registered at its
entry against what you now know. If one has genuinely occurred, quote it in
`invalidation_triggered`. If none has, leave that field null — the position stays open even when
uncomfortable, because an adverse price move is the stop's job and never counts as invalidation.
Carry the registered conditions forward unchanged unless the thesis itself has changed.

**Analyst package** (unchanged)

{reports}

Write the final decision.{get_brevity_instruction()}{get_language_instruction()}"""

        decision_md = invoke_structured_or_freetext(
            structured_llm,
            llm,
            prompt,
            render_instrument_decision,
            f"Instrument PM ({phase})",
            schema=InstrumentDecision,
        )

        if phase == "draft":
            return {"draft_decision": decision_md}

        # The final decision is what the memory log, signal processor, and the
        # hedge fund's position plans all read.
        return {
            "final_trade_decision": decision_md,
            # Kept populated so the audit log, CLI report writer, and backtest
            # scorer keep resolving the desk's view without special-casing.
            "investment_plan": state.get("draft_decision", decision_md),
            "trader_investment_plan": decision_md,
        }

    return functools.partial(instrument_pm_node, phase=phase)
