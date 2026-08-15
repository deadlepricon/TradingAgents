"""Prompt-hygiene guards for the analyst and debate agents.

Two classes of prompt defect had been shipping silently, because nothing
rendered an agent prompt and looked at it:

1. Every analyst was told to prefix its report with
   ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**``. Analyst reports are the
   first thing every downstream agent reads, so a domain specialist's trade
   verdict anchored the entire pipeline before the debate had run.

2. Debate agents were handed an empty opponent response under an instruction
   to "respond directly to each point made by" that opponent — pressuring the
   model to invent the position it was supposedly rebutting.

These tests render the real prompts and assert on their text.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from tradingagents.agents.analysts.fundamentals_analyst import create_fundamentals_analyst
from tradingagents.agents.analysts.market_analyst import create_market_analyst
from tradingagents.agents.analysts.news_analyst import create_news_analyst
from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
from tradingagents.agents.risk_mgmt.aggressive_debator import create_aggressive_debator
from tradingagents.agents.risk_mgmt.neutral_debator import create_neutral_debator
from tradingagents.agents.utils.agent_utils import (
    format_opposing_arguments,
    get_analyst_preamble,
)


class _RecordingLLM:
    """Stands in for a chat model, capturing the rendered prompt.

    The analyst nodes build ``prompt | llm.bind_tools(tools)``, so the right
    side only has to be a Runnable. A RunnableLambda records the formatted
    messages and returns a tool-call-free AIMessage, which ends the analyst's
    tool loop immediately.
    """

    def __init__(self) -> None:
        self.messages = None

    def _capture(self, value):
        self.messages = value.to_messages()
        return AIMessage(content="report body", tool_calls=[])

    def bind_tools(self, tools):
        self.bound_tools = [t.name for t in tools]
        return RunnableLambda(self._capture)

    # Debate agents call llm.invoke(prompt_string) directly.
    def invoke(self, prompt):
        self.messages = prompt
        return AIMessage(content="argument body")

    @property
    def system_text(self) -> str:
        if isinstance(self.messages, str):
            return self.messages
        return "\n".join(m.content for m in self.messages)


def _analyst_state(**overrides):
    state = {
        "company_of_interest": "NVDA",
        "trade_date": "2026-08-14",
        "asset_type": "stock",
        "instrument_context": "The instrument to analyze is `NVDA`.",
        "messages": [("human", "NVDA")],
    }
    state.update(overrides)
    return state


def _debate_state(**overrides):
    state = {
        "company_of_interest": "NVDA",
        "asset_type": "stock",
        "instrument_context": "The instrument to analyze is `NVDA`.",
        "market_report": "ADX 31. ATR 4.82.",
        "sentiment_report": "Bullish 7.1/10",
        "news_report": "Guidance raised.",
        "fundamentals_report": "Margins expanding.",
        "trader_investment_plan": "**Action**: Buy",
        "investment_debate_state": {
            "history": "", "bull_history": "", "bear_history": "",
            "current_response": "", "judge_decision": "", "count": 0,
        },
        "risk_debate_state": {
            "history": "", "aggressive_history": "", "conservative_history": "",
            "neutral_history": "", "latest_speaker": "",
            "current_aggressive_response": "",
            "current_conservative_response": "",
            "current_neutral_response": "",
            "judge_decision": "", "count": 0,
        },
    }
    state.update(overrides)
    return state


@pytest.mark.unit
class TestAnalystPreamble:
    def test_preamble_forbids_directional_verdict(self):
        text = get_analyst_preamble()
        assert "FINAL TRANSACTION PROPOSAL" not in text
        assert "buy / sell / hold recommendation" in text
        assert "portfolio manager" in text.lower()

    def test_preamble_tool_wording_matches_agent_capability(self):
        assert "provided tools" in get_analyst_preamble(has_tools=True)
        assert "provided tools" not in get_analyst_preamble(has_tools=False)

    @pytest.mark.parametrize(
        "factory",
        [create_market_analyst, create_news_analyst, create_fundamentals_analyst],
    )
    def test_analyst_prompt_carries_no_trade_verdict_instruction(self, factory):
        llm = _RecordingLLM()
        factory(llm)(_analyst_state())
        assert "FINAL TRANSACTION PROPOSAL" not in llm.system_text

    def test_news_analyst_can_reach_insider_transactions_for_equities(self):
        """The tool was on the news ToolNode but absent from bind_tools."""
        llm = _RecordingLLM()
        create_news_analyst(llm)(_analyst_state(asset_type="stock"))
        assert "get_insider_transactions" in llm.bound_tools

    def test_news_analyst_withholds_insider_transactions_for_crypto(self):
        llm = _RecordingLLM()
        create_news_analyst(llm)(_analyst_state(asset_type="crypto"))
        assert "get_insider_transactions" not in llm.bound_tools


@pytest.mark.unit
class TestCryptoFundamentalsShortCircuit:
    def test_crypto_skips_the_llm_entirely(self):
        llm = _RecordingLLM()
        result = create_fundamentals_analyst(llm)(_analyst_state(asset_type="crypto"))
        assert llm.messages is None, "no LLM call should be made for crypto"
        assert "Not applicable" in result["fundamentals_report"]
        assert "crypto asset" in result["fundamentals_report"]

    def test_stock_still_runs_the_agent(self):
        llm = _RecordingLLM()
        result = create_fundamentals_analyst(llm)(_analyst_state(asset_type="stock"))
        assert llm.messages is not None
        assert result["fundamentals_report"] == "report body"


@pytest.mark.unit
class TestOpposingArgumentFormatting:
    def test_opening_turn_forbids_inventing_the_opposition(self):
        block, has_any = format_opposing_arguments(
            [("conservative", ""), ("neutral", "   ")]
        )
        assert has_any is False
        assert "has spoken yet" in block
        assert "Do not invent" in block

    def test_partial_opposition_names_who_is_still_silent(self):
        block, has_any = format_opposing_arguments(
            [("aggressive", "Load up on it."), ("neutral", "")]
        )
        assert has_any is True
        assert "Load up on it." in block
        assert "neutral analyst has not spoken yet" in block

    def test_full_opposition_quotes_both(self):
        block, has_any = format_opposing_arguments(
            [("aggressive", "Upside is huge."), ("conservative", "Drawdown risk.")]
        )
        assert has_any is True
        assert "Upside is huge." in block
        assert "Drawdown risk." in block
        assert "has not spoken yet" not in block


@pytest.mark.unit
class TestDebateOpeningTurns:
    def test_bull_opening_turn_does_not_demand_a_rebuttal(self):
        llm = _RecordingLLM()
        create_bull_researcher(llm)(_debate_state())
        text = llm.system_text
        assert "bear analyst has not spoken yet" in text
        assert "refute the bear's concerns" not in text

    def test_bull_rebuts_once_the_bear_has_spoken(self):
        llm = _RecordingLLM()
        state = _debate_state()
        state["investment_debate_state"]["current_response"] = (
            "Bear Analyst: Margins are peaking."
        )
        create_bull_researcher(llm)(state)
        text = llm.system_text
        assert "Margins are peaking." in text
        assert "refute the bear's concerns" in text

    def test_bear_rebuts_the_bull_argument_it_was_given(self):
        llm = _RecordingLLM()
        state = _debate_state()
        state["investment_debate_state"]["current_response"] = (
            "Bull Analyst: Datacenter demand is accelerating."
        )
        create_bear_researcher(llm)(state)
        text = llm.system_text
        assert "Datacenter demand is accelerating." in text
        assert "refute the bull's claims" in text

    def test_aggressive_opening_turn_does_not_demand_a_rebuttal(self):
        llm = _RecordingLLM()
        create_aggressive_debator(llm)(_debate_state())
        text = llm.system_text
        assert "No other risk analyst has spoken yet" in text
        assert "Do not invent" in text

    def test_neutral_challenges_both_once_they_have_spoken(self):
        llm = _RecordingLLM()
        state = _debate_state()
        state["risk_debate_state"]["current_aggressive_response"] = (
            "Aggressive Analyst: Size it up."
        )
        state["risk_debate_state"]["current_conservative_response"] = (
            "Conservative Analyst: Halve it."
        )
        create_neutral_debator(llm)(state)
        text = llm.system_text
        assert "Size it up." in text
        assert "Halve it." in text
        assert "challenge both the Aggressive and Conservative Analysts" in text
