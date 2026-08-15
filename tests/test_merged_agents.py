"""Tests for the merged agent roster: Catalyst, Instrument PM, Red Team.

Covers the behaviour the merge is supposed to buy:

* one analyst answering "what changed", branching honestly on asset type
* one owner for rating *and* levels, so the agent setting the stop is the
  agent that can see the price structure
* an adversarial pass that attacks a written thesis and is allowed to
  conclude the thesis is fine
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from tradingagents.agents.analysts.catalyst_analyst import create_catalyst_analyst
from tradingagents.agents.managers.instrument_pm import create_instrument_pm
from tradingagents.agents.risk_mgmt.red_team import create_red_team
from tradingagents.agents.schemas import (
    InstrumentDecision,
    PortfolioRating,
    RedTeamCritique,
    RedTeamVerdict,
    render_instrument_decision,
    render_red_team_critique,
)
from tests.test_agent_prompt_hygiene import _RecordingLLM


def _state(**overrides):
    state = {
        "company_of_interest": "NVDA",
        "trade_date": "2026-08-14",
        "asset_type": "stock",
        "instrument_context": "The instrument to analyze is `NVDA`.",
        "ticker_brief": "## Desk context\n\nATR(14): $4.82",
        "messages": [("human", "NVDA")],
        "market_report": "ADX 31, ATR(14) 4.82, support 178.40.",
        "catalyst_report": "Earnings 2026-08-20. Supplier raised guidance.",
        "sentiment_report": "Bullish 7.1/10",
        "risk_report": "### Portfolio risk position (computed)\n- Gross exposure: 40.0%",
    }
    state.update(overrides)
    return state


def _structured_llm(captured: dict, result):
    """LLM whose structured binding captures the prompt and returns *result*."""
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: (
        captured.__setitem__("prompt", prompt) or result
    )
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm


@pytest.mark.unit
class TestCatalystAnalyst:
    def test_equities_get_statement_and_insider_tools(self):
        llm = _RecordingLLM()
        create_catalyst_analyst(llm)(_state(asset_type="stock"))
        assert "get_insider_transactions" in llm.bound_tools
        assert "get_income_statement" in llm.bound_tools
        assert "get_news" in llm.bound_tools

    def test_crypto_gets_no_company_tools(self):
        llm = _RecordingLLM()
        create_catalyst_analyst(llm)(_state(asset_type="crypto"))
        assert llm.bound_tools == ["get_news", "get_global_news"]

    def test_crypto_prompt_admits_the_missing_data_sources(self):
        """Better to name the gap than let the model improvise on-chain data."""
        llm = _RecordingLLM()
        create_catalyst_analyst(llm)(_state(asset_type="crypto"))
        # The prompt is hard-wrapped, so compare on normalised whitespace.
        text = " ".join(llm.system_text.split())
        assert "no on-chain data" in text
        assert "Do not analyse it as a company" in text
        assert "no financial statements, no earnings, and no insiders" in text

    def test_prompt_is_scoped_to_the_holding_window(self):
        llm = _RecordingLLM()
        create_catalyst_analyst(llm)(_state())
        assert "3-10 trading day" in llm.system_text

    def test_writes_the_catalyst_report_key(self):
        llm = _RecordingLLM()
        result = create_catalyst_analyst(llm)(_state())
        assert result["catalyst_report"] == "report body"


@pytest.mark.unit
class TestInstrumentPM:
    def _decision(self):
        return InstrumentDecision(
            rating=PortfolioRating.BUY,
            thesis="Trend intact, earnings catalyst inside the window.",
            entry_price=185.0,
            stop_loss=175.4,
            take_profit=201.0,
            position_sizing="8% of portfolio",
            key_risks="Earnings miss.",
        )

    def test_draft_sees_every_analyst_report(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        create_instrument_pm(llm, phase="draft")(_state())
        prompt = captured["prompt"]
        assert "ADX 31" in prompt
        assert "Earnings 2026-08-20" in prompt
        assert "Bullish 7.1/10" in prompt

    def test_draft_writes_only_the_draft_key(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        result = create_instrument_pm(llm, phase="draft")(_state())
        assert set(result) == {"draft_decision"}
        assert "**Rating**: Buy" in result["draft_decision"]

    def test_draft_is_told_computed_levels_beat_report_prose(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        create_instrument_pm(llm, phase="draft")(_state())
        assert "the computed figures win" in captured["prompt"]
        assert "inside one ATR" in captured["prompt"]

    def test_final_receives_the_draft_and_the_critique(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        create_instrument_pm(llm, phase="final")(
            _state(
                draft_decision="**Rating**: Overweight",
                red_team_critique="**Verdict**: thesis_weakened",
            )
        )
        prompt = captured["prompt"]
        assert "**Rating**: Overweight" in prompt
        assert "thesis_weakened" in prompt

    def test_final_is_allowed_to_hold_its_position(self):
        """An agent that concedes to every objection is as useless as one that never does."""
        captured = {}
        llm = _structured_llm(captured, self._decision())
        create_instrument_pm(llm, phase="final")(_state())
        assert "hold your position" in captured["prompt"]
        assert "Conceding to every objection" in captured["prompt"]

    def test_final_populates_the_keys_downstream_consumers_read(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        result = create_instrument_pm(llm, phase="final")(
            _state(draft_decision="**Rating**: Overweight")
        )
        assert "**Rating**: Buy" in result["final_trade_decision"]
        assert result["investment_plan"] == "**Rating**: Overweight"
        assert result["trader_investment_plan"] == result["final_trade_decision"]

    def test_falls_back_to_split_reports_for_an_older_state(self):
        captured = {}
        llm = _structured_llm(captured, self._decision())
        create_instrument_pm(llm, phase="draft")(
            _state(
                catalyst_report="",
                news_report="Legacy news body.",
                fundamentals_report="Legacy fundamentals body.",
            )
        )
        prompt = captured["prompt"]
        assert "Legacy news body." in prompt
        assert "Legacy fundamentals body." in prompt


@pytest.mark.unit
class TestRedTeam:
    def _critique(self, verdict=RedTeamVerdict.HOLDS):
        return RedTeamCritique(
            strongest_objection="Guidance raise is a quarter old.",
            overlooked_risks="Concentrated in one asset class.",
            verdict=verdict,
        )

    def test_sees_the_draft_and_the_computed_risk_position(self):
        captured = {}
        llm = _structured_llm(captured, self._critique())
        create_red_team(llm)(_state(draft_decision="**Rating**: Buy"))
        prompt = captured["prompt"]
        assert "**Rating**: Buy" in prompt
        assert "Gross exposure: 40.0%" in prompt

    def test_is_told_to_attack_reasoning_not_direction(self):
        captured = {}
        llm = _structured_llm(captured, self._critique())
        create_red_team(llm)(_state(draft_decision="**Rating**: Buy"))
        prompt = captured["prompt"]
        assert "not the direction" in prompt
        assert "I would have gone the other way" in prompt

    def test_is_permitted_to_conclude_the_thesis_is_sound(self):
        """Guards the failure mode where every trade gets condemned."""
        captured = {}
        llm = _structured_llm(captured, self._critique())
        create_red_team(llm)(_state(draft_decision="**Rating**: Buy"))
        prompt = captured["prompt"]
        assert "Be honest about a sound thesis" in prompt
        assert "Manufacturing a fatal flaw" in prompt

    def test_writes_only_the_critique_key(self):
        captured = {}
        llm = _structured_llm(captured, self._critique())
        result = create_red_team(llm)(_state(draft_decision="**Rating**: Buy"))
        assert set(result) == {"red_team_critique"}
        assert "thesis_holds" in result["red_team_critique"]


@pytest.mark.unit
class TestRenderers:
    def test_instrument_decision_keeps_the_parseable_rating_header(self):
        from tradingagents.agents.utils.rating import parse_rating

        md = render_instrument_decision(
            InstrumentDecision(
                rating=PortfolioRating.UNDERWEIGHT,
                thesis="Momentum fading.",
                stop_loss=190.0,
                take_profit=160.0,
            )
        )
        assert parse_rating(md) == "Underweight"
        # hedge_fund.trade_rules regexes these out into a live PositionPlan.
        assert "**Stop Loss**: 190.0" in md
        assert "**Take Profit**: 160.0" in md

    def test_optional_decision_fields_are_omitted_when_absent(self):
        md = render_instrument_decision(
            InstrumentDecision(rating=PortfolioRating.HOLD, thesis="Balanced.")
        )
        assert "Stop Loss" not in md
        assert "Position Sizing" not in md

    def test_critique_renders_verdict_and_objection(self):
        md = render_red_team_critique(
            RedTeamCritique(
                strongest_objection="Stop is inside one ATR.",
                overlooked_risks="None material.",
                verdict=RedTeamVerdict.WEAKENED,
                suggested_adjustments="Widen the stop.",
            )
        )
        assert "**Verdict**: thesis_weakened" in md
        assert "Stop is inside one ATR." in md
        assert "Widen the stop." in md
