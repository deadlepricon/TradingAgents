"""Regression tests for the structured-output fallback path.

The behavioural eval suite caught deepseek returning ``None`` from structured
calls roughly one time in three to six, across several schemas and models. The
old helper let ``render(None)`` raise, swallowed it, and returned raw prose.

That mattered because the rendered markdown is a contract, not decoration:
``parse_rating`` reads ``**Rating**:`` out of it and
``build_position_plan`` regexes ``**Stop Loss**`` into the levels that govern
real automatic exits. Losing the contract meant a live position silently took
the config-default percentage stop instead of the ATR-derived one.

Everything here is offline; no test in this file makes a model call.
"""

from __future__ import annotations

import pytest

from tradingagents.agents.schemas import (
    InstrumentDecision,
    PortfolioRating,
    RedTeamCritique,
    RedTeamVerdict,
    render_instrument_decision,
    render_red_team_critique,
)
from tradingagents.agents.utils.structured import (
    extract_json_blob,
    invoke_structured_or_freetext,
    json_contract,
)

_DECISION = InstrumentDecision(
    rating=PortfolioRating.OVERWEIGHT,
    thesis="Trend intact above the 20 and 50 SMA.",
    entry_price=185.2,
    stop_loss=173.0,
    take_profit=197.5,
    invalidation_conditions=["Daily close below the 20 SMA at $178.90"],
)

_DECISION_JSON = (
    '{"rating": "Overweight", "thesis": "Trend intact above the 20 and 50 SMA.", '
    '"entry_price": 185.2, "stop_loss": 173.0, "take_profit": 197.5, '
    '"position_sizing": null, "time_horizon": null, "key_risks": "", '
    '"invalidation_conditions": ["Daily close below the 20 SMA at $178.90"], '
    '"invalidation_triggered": null}'
)


class _Structured:
    """Structured binding that yields a scripted sequence of results."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        value = self.results[min(self.calls - 1, len(self.results) - 1)]
        if isinstance(value, Exception):
            raise value
        return value


class _Plain:
    """Plain LLM that records prompts and returns a scripted response."""

    def __init__(self, content):
        self.content = content
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        content = (
            self.content(prompt) if callable(self.content) else self.content
        )
        return type("R", (), {"content": content})()


def _invoke(structured, plain, prompt="decide", schema=InstrumentDecision):
    return invoke_structured_or_freetext(
        structured, plain, prompt, render_instrument_decision, "Test PM",
        schema=schema,
    )


@pytest.mark.unit
class TestHappyPath:
    def test_valid_structured_result_renders_once(self):
        structured = _Structured(_DECISION)
        plain = _Plain("should not be used")
        out = _invoke(structured, plain)
        assert "**Rating**: Overweight" in out
        assert "**Stop Loss**: 173.0" in out
        assert structured.calls == 1
        assert plain.prompts == []


@pytest.mark.unit
class TestNoneResult:
    """The exact failure the eval suite surfaced."""

    def test_none_then_success_retries_and_keeps_the_contract(self):
        structured = _Structured(None, _DECISION)
        plain = _Plain("prose")
        out = _invoke(structured, plain)
        assert structured.calls == 2, "should retry the structured call"
        assert "**Stop Loss**: 173.0" in out
        assert plain.prompts == [], "retry succeeded, so no fallback needed"

    def test_persistent_none_recovers_the_contract_via_json(self):
        structured = _Structured(None, None)
        plain = _Plain(_DECISION_JSON)
        out = _invoke(structured, plain)
        assert "**Rating**: Overweight" in out
        assert "**Stop Loss**: 173.0" in out
        assert "**Take Profit**: 197.5" in out

    def test_the_levels_survive_into_a_real_position_plan(self):
        """End-to-end: the fallback still produces working automatic exits."""
        from hedge_fund.trade_rules import build_position_plan

        structured = _Structured(None, None)
        out = _invoke(structured, _Plain(_DECISION_JSON))
        plan = build_position_plan(
            ticker="NVDA", side="long", entry_price=185.2,
            rating="Overweight", thesis=out,
        )
        assert plan.stop_loss == pytest.approx(173.0)
        assert plan.take_profit == pytest.approx(197.5)
        assert plan.invalidation_conditions == [
            "Daily close below the 20 SMA at $178.90"
        ]

    def test_rating_stays_parseable_through_the_fallback(self):
        from tradingagents.agents.utils.rating import parse_rating

        out = _invoke(_Structured(None, None), _Plain(_DECISION_JSON))
        assert parse_rating(out) == "Overweight"


@pytest.mark.unit
class TestOtherFailureModes:
    def test_raised_exception_is_retried(self):
        structured = _Structured(RuntimeError("transient"), _DECISION)
        out = _invoke(structured, _Plain("prose"))
        assert structured.calls == 2
        assert "**Rating**: Overweight" in out

    def test_wrong_type_is_treated_as_a_failure(self):
        structured = _Structured(
            RedTeamCritique(
                strongest_objection="x", overlooked_risks="y",
                verdict=RedTeamVerdict.HOLDS,
            ),
            _DECISION,
        )
        out = _invoke(structured, _Plain("prose"))
        assert structured.calls == 2
        assert "**Rating**: Overweight" in out

    def test_fenced_json_is_still_parsed(self):
        plain = _Plain(f"Here you go:\n```json\n{_DECISION_JSON}\n```\nDone.")
        out = _invoke(_Structured(None, None), plain)
        assert "**Stop Loss**: 173.0" in out

    def test_unparseable_json_degrades_to_prose_as_a_last_resort(self):
        plain = _Plain("I think you should probably buy this one.")
        out = _invoke(_Structured(None, None), plain)
        assert out == "I think you should probably buy this one."

    def test_no_structured_binding_still_uses_the_json_contract(self):
        plain = _Plain(_DECISION_JSON)
        out = _invoke(None, plain)
        assert "**Stop Loss**: 173.0" in out

    def test_without_a_schema_it_falls_back_to_prose(self):
        """Back-compat for any caller that has not passed a schema."""
        plain = _Plain("free text")
        out = invoke_structured_or_freetext(
            _Structured(None, None), plain, "p",
            render_instrument_decision, "Test PM",
        )
        assert out == "free text"


@pytest.mark.unit
class TestJSONContract:
    def test_contract_names_every_schema_field(self):
        contract = json_contract(InstrumentDecision)
        for field in InstrumentDecision.model_fields:
            assert f'"{field}"' in contract

    def test_contract_enumerates_enum_values(self):
        contract = json_contract(InstrumentDecision)
        assert "'Buy'" in contract and "'Sell'" in contract

    def test_contract_marks_arrays_and_nullables(self):
        contract = json_contract(InstrumentDecision)
        assert "array of string" in contract
        assert "or null" in contract

    def test_contract_forbids_commentary(self):
        assert "no markdown fences" in json_contract(RedTeamCritique)

    def test_contract_is_appended_to_a_string_prompt(self):
        plain = _Plain(_DECISION_JSON)
        _invoke(_Structured(None, None), plain, prompt="ORIGINAL PROMPT")
        assert plain.prompts[0].startswith("ORIGINAL PROMPT")
        assert '"stop_loss"' in plain.prompts[0]

    def test_contract_is_appended_to_a_message_list_prompt(self):
        """The trader passes a list of message dicts rather than a string."""
        plain = _Plain(_DECISION_JSON)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "USER CONTENT"},
        ]
        invoke_structured_or_freetext(
            _Structured(None, None), plain, messages,
            render_instrument_decision, "Trader", schema=InstrumentDecision,
        )
        sent = plain.prompts[0]
        assert isinstance(sent, list)
        assert sent[-1]["content"].startswith("USER CONTENT")
        assert '"stop_loss"' in sent[-1]["content"]
        assert sent[0]["content"] == "sys", "earlier turns must be untouched"
        assert messages[-1]["content"] == "USER CONTENT", "caller's list not mutated"


@pytest.mark.unit
class TestExtractJSONBlob:
    def test_bare_object(self):
        assert extract_json_blob('{"a": 1}') == '{"a": 1}'

    def test_fenced_object(self):
        assert extract_json_blob('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_object_with_surrounding_prose(self):
        assert extract_json_blob('Sure!\n{"a": 1}\nHope that helps') == '{"a": 1}'

    def test_no_object_returns_input(self):
        assert extract_json_blob("no json here") == "no json here"


@pytest.mark.unit
class TestRedTeamContract:
    """The other schema the eval caught failing."""

    def test_verdict_survives_the_fallback(self):
        critique_json = (
            '{"strongest_objection": "Guidance is stale.", '
            '"overlooked_risks": "Concentration.", "evidence_problems": "", '
            '"verdict": "thesis_broken", "suggested_adjustments": "Cut size."}'
        )
        out = invoke_structured_or_freetext(
            _Structured(None, None), _Plain(critique_json), "critique",
            render_red_team_critique, "Red Team", schema=RedTeamCritique,
        )
        assert "**Verdict**: thesis_broken" in out
        assert "Guidance is stale." in out
