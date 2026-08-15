"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

import functools

from langchain_core.messages import AIMessage

from tradingagents.agents.schemas import TraderProposal, render_trader_proposal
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


def create_trader(llm):
    structured_llm = bind_structured(llm, TraderProposal, "Trader")

    def trader_node(state, name):
        company_name = state["company_of_interest"]
        instrument_context = get_instrument_context_from_state(state)
        investment_plan = state["investment_plan"]

        # The trader sets ``entry_price`` and ``stop_loss``, and those numbers
        # are parsed straight out of this output into a live PositionPlan that
        # governs real automatic exits (hedge_fund/trade_rules.py). Until now
        # this node received only ``investment_plan`` — no price, no ATR, no
        # support/resistance — so every stop level in the book was invented by
        # the one agent with no market data in front of it. The market report
        # leads because it is the only source of actual price structure.
        market_report = state.get("market_report", "")
        sentiment_report = state.get("sentiment_report", "")
        news_report = state.get("news_report", "")
        fundamentals_report = state.get("fundamentals_report", "")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a trading agent turning a research plan into a concrete "
                    "transaction proposal. Provide a specific recommendation to buy, "
                    "sell, or hold, and anchor every number you quote in the analysts' "
                    "reports below.\n\n"
                    "Rules for price levels:\n"
                    "- Derive entry_price and stop_loss from the verified price "
                    "structure in the desk context, which is computed from OHLCV "
                    "data. Where the market report disagrees with it, the computed "
                    "figures win.\n"
                    "- Size the stop against ATR, not a round percentage: a stop inside "
                    "one ATR of entry will be taken out by ordinary noise well before "
                    "a multi-day thesis has had time to play out.\n"
                    "- If no usable price or volatility figure is available, leave "
                    "entry_price and stop_loss null rather than guessing. Downstream "
                    "defaults are safer than a fabricated level."
                    + get_brevity_instruction()
                    + get_language_instruction()
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Here is the full analyst package for {company_name}. "
                    f"{instrument_context}"
                    f"{get_ticker_brief_from_state(state)}\n\n"
                    f"## Market / technical report (price structure, ATR, key levels)\n"
                    f"{market_report or '(unavailable)'}\n\n"
                    f"## Sentiment report\n{sentiment_report or '(unavailable)'}\n\n"
                    f"## News report\n{news_report or '(unavailable)'}\n\n"
                    f"## Fundamentals report\n{fundamentals_report or '(unavailable)'}\n\n"
                    f"## Research Manager's investment plan\n{investment_plan}\n\n"
                    f"Turn this into a transaction proposal. The research plan sets the "
                    f"direction; the market report sets the levels."
                ),
            },
        ]

        trader_plan = invoke_structured_or_freetext(
            structured_llm,
            llm,
            messages,
            render_trader_proposal,
            "Trader",
            schema=TraderProposal,
        )

        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
