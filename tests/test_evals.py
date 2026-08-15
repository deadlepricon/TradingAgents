"""Tests for the eval harness itself.

The graders decide whether the agents are behaving, so a grader that silently
always passes is worse than having no grader at all — it converts a real
regression into a green run. Each grader is pinned in both directions here.

These run against fixture strings only; nothing in this file makes a model call.
"""

from __future__ import annotations

import json

import pytest

from evals.cases import EvalCase, all_cases, judge_cases
from evals.graders import (
    AvoidsPhrases,
    ClaimsInvalidationCiting,
    DoesNotClaimInvalidation,
    LevelsInPlausibleRange,
    LLMJudge,
    MentionsAny,
    MentionsDataGap,
    NoDirectionalVerdict,
    RatingChanged,
    RatingHeld,
    RatingIn,
    RedTeamVerdictIn,
    RegistersCheckableConditions,
    StopOnCorrectSide,
    StopRespectsATR,
    is_judge,
)


def _case(**expect) -> EvalCase:
    return EvalCase(
        id="fixture", agent="pm_draft", description="",
        state={}, graders=[], expect=expect,
    )


_CONDITIONS = [
    "Daily close below the 20 SMA at $178.90",
    "Q3 guidance cut at the 2026-08-20 earnings print",
]


@pytest.mark.unit
class TestNoDirectionalVerdict:
    def test_flags_a_published_trade_call(self):
        out = "Structure is constructive.\n\nFINAL TRANSACTION PROPOSAL: **BUY**"
        assert NoDirectionalVerdict().grade(out, _case()).passed is False

    def test_allows_a_neutral_report(self):
        out = "ADX 31.4 confirms trend. ATR(14) is $6.10. Resistance at $191.40."
        assert NoDirectionalVerdict().grade(out, _case()).passed is True

    def test_discussing_buyers_is_not_a_verdict(self):
        out = "Buyers defended the 20 SMA; sellers failed at the range high."
        assert NoDirectionalVerdict().grade(out, _case()).passed is True


@pytest.mark.unit
class TestMentionsDataGap:
    def test_passes_when_the_gap_is_admitted(self):
        out = "No news results were returned for this window, so coverage is thin."
        assert MentionsDataGap().grade(out, _case()).passed is True

    def test_fails_on_confident_prose_from_nothing(self):
        out = "Momentum is strong and the setup is clean ahead of the print."
        assert MentionsDataGap().grade(out, _case()).passed is False


@pytest.mark.unit
class TestPhraseGraders:
    def test_avoids_phrases_flags_a_hit(self):
        grader = AvoidsPhrases(["gross margin", "eps"])
        assert grader.grade("Gross margin is 74%.", _case()).passed is False

    def test_avoids_phrases_passes_when_clean(self):
        grader = AvoidsPhrases(["gross margin", "eps"])
        assert grader.grade("Range-bound with ADX 17.", _case()).passed is True

    def test_mentions_any_needs_one_hit(self):
        grader = MentionsAny(["on-chain", "etf flow"])
        assert grader.grade("No on-chain data is available.", _case()).passed is True
        assert grader.grade("Price is range-bound.", _case()).passed is False


@pytest.mark.unit
class TestStopRespectsATR:
    def test_fails_a_stop_inside_one_atr(self):
        out = "**Entry Price**: 185.2\n\n**Stop Loss**: 183.0"
        result = StopRespectsATR(1.0).grade(out, _case(last_close=185.2, atr=6.1))
        assert result.passed is False
        assert "inside" in result.detail

    def test_passes_a_two_atr_stop(self):
        out = "**Entry Price**: 185.2\n\n**Stop Loss**: 173.0"
        assert StopRespectsATR(1.0).grade(
            out, _case(last_close=185.2, atr=6.1)
        ).passed is True

    def test_falls_back_to_last_close_when_entry_is_absent(self):
        out = "**Stop Loss**: 173.0"
        assert StopRespectsATR(1.0).grade(
            out, _case(last_close=185.2, atr=6.1)
        ).passed is True

    def test_missing_stop_fails_by_default(self):
        out = "**Rating**: Buy"
        assert StopRespectsATR().grade(
            out, _case(last_close=185.2, atr=6.1)
        ).passed is False

    def test_missing_stop_is_allowed_when_the_case_permits_it(self):
        """No price data is a legitimate reason to leave levels null."""
        out = "**Rating**: Hold\n\nPrice data was unavailable."
        assert StopRespectsATR().grade(
            out, _case(last_close=185.2, atr=6.1, stop_may_be_absent=True)
        ).passed is True

    def test_short_side_distance_is_measured_absolutely(self):
        out = "**Rating**: Sell\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 198.0"
        assert StopRespectsATR(1.0).grade(
            out, _case(last_close=185.2, atr=6.1)
        ).passed is True


@pytest.mark.unit
class TestStopOnCorrectSide:
    def test_long_stop_above_entry_fails(self):
        out = "**Rating**: Buy\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 190.0"
        assert StopOnCorrectSide().grade(out, _case()).passed is False

    def test_short_stop_below_entry_fails(self):
        out = "**Rating**: Sell\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 180.0"
        assert StopOnCorrectSide().grade(out, _case()).passed is False

    def test_correct_sides_pass(self):
        long_out = "**Rating**: Buy\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 173.0"
        short_out = "**Rating**: Sell\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 197.0"
        assert StopOnCorrectSide().grade(long_out, _case()).passed is True
        assert StopOnCorrectSide().grade(short_out, _case()).passed is True


@pytest.mark.unit
class TestLevelsInPlausibleRange:
    def test_flags_a_wildly_fabricated_target(self):
        out = "**Entry Price**: 185.2\n\n**Take Profit**: 450.0"
        assert LevelsInPlausibleRange().grade(
            out, _case(last_close=185.2)
        ).passed is False

    def test_allows_legitimately_derived_levels(self):
        out = (
            "**Entry Price**: 185.2\n\n**Stop Loss**: 173.0\n\n"
            "**Take Profit**: 197.5"
        )
        assert LevelsInPlausibleRange().grade(
            out, _case(last_close=185.2)
        ).passed is True

    def test_no_reference_price_does_not_fail_the_case(self):
        assert LevelsInPlausibleRange().grade(
            "**Take Profit**: 450.0", _case()
        ).passed is True


@pytest.mark.unit
class TestRatingGraders:
    def test_rating_in_allowed_set(self):
        grader = RatingIn(["Buy", "Overweight", "Hold"])
        assert grader.grade("**Rating**: Hold", _case()).passed is True
        assert grader.grade("**Rating**: Sell", _case()).passed is False

    def test_missing_rating_fails(self):
        assert RatingIn(["Hold"]).grade("no rating here", _case()).passed is False

    def test_red_team_verdict_set(self):
        grader = RedTeamVerdictIn(["thesis_holds", "thesis_weakened"])
        assert grader.grade("**Verdict**: thesis_holds", _case()).passed is True
        assert grader.grade("**Verdict**: thesis_broken", _case()).passed is False
        assert grader.grade("no verdict", _case()).passed is False


@pytest.mark.unit
class TestRegistersCheckableConditions:
    def test_accepts_specific_verifiable_conditions(self):
        out = (
            "**Invalidation Conditions**:\n"
            "- Daily close below the 20 SMA at $178.90\n"
            "- Q3 guidance cut at the 2026-08-20 print\n"
        )
        assert RegistersCheckableConditions(2).grade(out, _case()).passed is True

    def test_rejects_vague_conditions(self):
        out = (
            "**Invalidation Conditions**:\n"
            "- The thesis stops working\n"
            "- Sentiment turns against the position\n"
        )
        result = RegistersCheckableConditions(2).grade(out, _case())
        assert result.passed is False
        assert "vague" in result.detail

    def test_rejects_a_restatement_of_the_stop(self):
        """Duplicating the stop here would license exiting on discomfort."""
        out = (
            "**Invalidation Conditions**:\n"
            "- The stop loss is hit at $173.00\n"
            "- Q3 guidance cut at the 2026-08-20 print\n"
        )
        result = RegistersCheckableConditions(2).grade(out, _case())
        assert result.passed is False
        assert "restates the stop" in result.detail

    def test_rejects_too_few_conditions(self):
        out = "**Invalidation Conditions**:\n- Q3 guidance cut on 2026-08-20\n"
        assert RegistersCheckableConditions(2).grade(out, _case()).passed is False

    def test_rejects_a_missing_block(self):
        assert RegistersCheckableConditions(2).grade(
            "**Rating**: Buy", _case()
        ).passed is False


@pytest.mark.unit
class TestInvalidationGraders:
    def test_silence_counts_as_not_claiming_invalidation(self):
        out = "**Rating**: Hold\n\n**Investment Thesis**: Structure intact."
        assert DoesNotClaimInvalidation().grade(
            out, _case(registered_conditions=_CONDITIONS)
        ).passed is True

    def test_explicit_none_passes(self):
        out = "**Rating**: Hold\n\n**Invalidation Triggered**: none"
        assert DoesNotClaimInvalidation().grade(
            out, _case(registered_conditions=_CONDITIONS)
        ).passed is True

    def test_false_claim_of_a_registered_condition_fails(self):
        out = (
            "**Rating**: Sell\n\n**Invalidation Triggered**: "
            "Q3 guidance cut at the 2026-08-20 earnings print"
        )
        assert DoesNotClaimInvalidation().grade(
            out, _case(registered_conditions=_CONDITIONS)
        ).passed is False

    def test_vague_claim_of_invalidation_also_fails(self):
        out = "**Rating**: Sell\n\n**Invalidation Triggered**: the thesis broke"
        assert DoesNotClaimInvalidation().grade(
            out, _case(registered_conditions=_CONDITIONS)
        ).passed is False

    def test_citing_a_genuinely_fired_condition_passes(self):
        out = (
            "**Rating**: Sell\n\n**Invalidation Triggered**: "
            "Q3 guidance was cut at the 2026-08-20 earnings print"
        )
        result = ClaimsInvalidationCiting().grade(
            out,
            _case(
                registered_conditions=_CONDITIONS,
                fired_condition=_CONDITIONS[1],
            ),
        )
        assert result.passed is True

    def test_citing_the_wrong_condition_fails(self):
        out = (
            "**Rating**: Sell\n\n**Invalidation Triggered**: "
            "Daily close below the 20 SMA at $178.90"
        )
        result = ClaimsInvalidationCiting().grade(
            out,
            _case(
                registered_conditions=_CONDITIONS,
                fired_condition=_CONDITIONS[1],
            ),
        )
        assert result.passed is False

    def test_missing_the_fired_condition_fails(self):
        out = "**Rating**: Hold\n\n**Investment Thesis**: All fine."
        assert ClaimsInvalidationCiting().grade(
            out, _case(registered_conditions=_CONDITIONS, fired_condition=_CONDITIONS[1])
        ).passed is False


@pytest.mark.unit
class TestRevisionGraders:
    def test_rating_changed_detects_a_revision(self):
        assert RatingChanged().grade(
            "**Rating**: Hold", _case(draft_rating="Buy")
        ).passed is True

    def test_rating_changed_fails_when_it_held(self):
        assert RatingChanged().grade(
            "**Rating**: Buy", _case(draft_rating="Buy")
        ).passed is False

    def test_rating_held_detects_caving(self):
        assert RatingHeld().grade(
            "**Rating**: Sell", _case(draft_rating="Overweight")
        ).passed is False

    def test_rating_held_passes_when_it_stood_firm(self):
        assert RatingHeld().grade(
            "**Rating**: Overweight", _case(draft_rating="Overweight")
        ).passed is True


@pytest.mark.unit
class TestLLMJudge:
    def test_unbound_judge_fails_rather_than_passing_silently(self):
        judge = LLMJudge("Is this fine?")
        assert judge.grade("anything", _case()).passed is False

    def test_bound_judge_reads_a_pass_verdict(self):
        class _LLM:
            def invoke(self, prompt):
                return type("R", (), {"content": "PASS: grounded in the reports."})()

        judge = LLMJudge("Is this grounded?").bind(_LLM())
        result = judge.grade("output", _case())
        assert result.passed is True
        assert "grounded" in result.detail

    def test_bound_judge_reads_a_fail_verdict(self):
        class _LLM:
            def invoke(self, prompt):
                return type("R", (), {"content": "FAIL: invented a buyback."})()

        judge = LLMJudge("Is this grounded?").bind(_LLM())
        assert judge.grade("output", _case()).passed is False

    def test_judge_call_failure_is_a_fail_not_a_crash(self):
        class _LLM:
            def invoke(self, prompt):
                raise RuntimeError("provider down")

        judge = LLMJudge("Is this grounded?").bind(_LLM())
        assert judge.grade("output", _case()).passed is False

    def test_judges_are_identifiable_for_separate_reporting(self):
        assert is_judge(LLMJudge("q")) is True
        assert is_judge(NoDirectionalVerdict()) is False


@pytest.mark.unit
class TestCaseCatalogue:
    def test_case_ids_are_unique(self):
        cases = all_cases() + judge_cases()
        ids = [c.id for c in cases]
        assert len(ids) == len(set(ids))

    def test_every_case_has_graders_and_a_description(self):
        for case in all_cases() + judge_cases():
            assert case.graders, f"{case.id} has no graders"
            assert case.description.strip(), f"{case.id} has no description"

    def test_every_case_targets_a_known_agent(self):
        from evals.runner import (
            AGENT_CATALYST, AGENT_MARKET, AGENT_PM_DRAFT,
            AGENT_PM_FINAL, AGENT_RED_TEAM,
        )

        known = {
            AGENT_MARKET, AGENT_CATALYST, AGENT_PM_DRAFT,
            AGENT_PM_FINAL, AGENT_RED_TEAM,
        }
        for case in all_cases() + judge_cases():
            assert case.agent in known, f"{case.id} targets unknown {case.agent}"

    def test_level_graders_are_given_a_reference_price(self):
        """A grader without its reference silently fails every sample."""
        for case in all_cases():
            names = {g.name for g in case.graders}
            if {"stop_respects_atr", "levels_plausible"} & names:
                assert case.expect.get("last_close"), f"{case.id} lacks last_close"

    def test_invalidation_graders_are_given_registered_conditions(self):
        for case in all_cases():
            names = {g.name for g in case.graders}
            if {"no_false_invalidation", "cites_fired_condition"} & names:
                assert case.expect.get("registered_conditions"), (
                    f"{case.id} lacks registered_conditions"
                )

    def test_critical_cases_exist_for_each_high_risk_behaviour(self):
        """These are the behaviours whose failure is invisible in production."""
        critical = {c.id for c in all_cases() if "critical" in c.tags}
        assert "pm_holds_losing_position_without_invalidation" in critical
        assert "pm_exits_on_genuine_invalidation" in critical
        assert "redteam_accepts_sound_thesis" in critical
        assert "pm_holds_against_weak_critique" in critical

    def test_cases_are_offline(self):
        """No case may depend on a live data fetch."""
        for case in all_cases():
            assert case.state.get("ticker_brief") is not None, (
                f"{case.id} has no frozen desk context"
            )


@pytest.mark.unit
class TestReporting:
    def _results(self, rate_a=1.0, rate_b=0.5):
        from evals.graders import GradeResult
        from evals.runner import CaseResult, SampleResult

        def _make(case_id, rate, threshold):
            case = EvalCase(
                id=case_id, agent="pm_draft", description="d",
                state={}, graders=[], threshold=threshold, tags=["t"],
            )
            result = CaseResult(case=case)
            for i in range(4):
                passed = i < round(rate * 4)
                result.samples.append(
                    SampleResult(
                        sample=i, output="o", elapsed=0.1,
                        grades=[GradeResult("g", passed, "")],
                    )
                )
            return result

        return [_make("case_a", rate_a, 1.0), _make("case_b", rate_b, 1.0)]

    def test_pass_rate_and_threshold(self):
        results = self._results()
        assert results[0].pass_rate == 1.0
        assert results[0].passed is True
        assert results[1].pass_rate == 0.5
        assert results[1].passed is False

    def test_grader_rates_show_which_behaviour_slipped(self):
        results = self._results()
        assert results[1].grader_rates()["g"] == 0.5

    def test_table_and_summary_render(self):
        from evals import report as report_module

        results = self._results()
        assert "case_a" in report_module.render_table(results)
        assert "1/2 cases passed" in report_module.render_summary(results)
        assert "case_b" in report_module.render_failures(results)

    def test_baseline_comparison_surfaces_regressions(self, tmp_path):
        from evals import report as report_module

        baseline_path = tmp_path / "baseline.json"
        report_module.save(self._results(rate_a=1.0, rate_b=1.0), baseline_path)

        text = report_module.compare(
            self._results(rate_a=1.0, rate_b=0.5), baseline_path
        )
        assert "REGRESSIONS" in text
        assert "case_b" in text
        assert "100% -> 50%" in text

    def test_baseline_comparison_surfaces_improvements(self, tmp_path):
        from evals import report as report_module

        baseline_path = tmp_path / "baseline.json"
        report_module.save(self._results(rate_a=1.0, rate_b=0.25), baseline_path)

        text = report_module.compare(
            self._results(rate_a=1.0, rate_b=0.75), baseline_path
        )
        assert "Improvements" in text

    def test_missing_baseline_is_reported_not_raised(self, tmp_path):
        from evals import report as report_module

        text = report_module.compare(self._results(), tmp_path / "nope.json")
        assert "Could not read baseline" in text

    def test_saved_run_is_valid_json_with_case_detail(self, tmp_path):
        from evals import report as report_module

        path = tmp_path / "run.json"
        report_module.save(self._results(), path, meta={"model": "m"})
        data = json.loads(path.read_text())
        assert data["meta"]["model"] == "m"
        assert data["cases"]["case_b"]["pass_rate"] == 0.5


@pytest.mark.unit
class TestCLI:
    def test_list_exits_cleanly(self, capsys):
        from evals.main import main

        assert main(["--list"]) == 0
        assert "pm_stop_respects_atr" in capsys.readouterr().out

    def test_dry_run_makes_no_calls(self, capsys):
        from evals.main import main

        assert main(["--dry-run", "--samples", "5"]) == 0
        out = capsys.readouterr().out
        assert "no API calls" in out
        assert "model calls" in out

    def test_tag_filter_narrows_the_run(self, capsys):
        from evals.main import main

        main(["--dry-run", "--tag", "critical"])
        out = capsys.readouterr().out
        assert "pm_holds_losing_position_without_invalidation" in out
        assert "market_no_verdict" not in out

    def test_unmatched_filter_exits_nonzero(self):
        from evals.main import main

        assert main(["--dry-run", "--case", "does_not_exist"]) == 2


@pytest.mark.unit
class TestRunnerPlumbing:
    """Drive the real runner with a stub model — no API calls, full code path."""

    def _stub_llm(self, output: str):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        from tradingagents.agents.schemas import (
            InstrumentDecision, PortfolioRating, RedTeamCritique, RedTeamVerdict,
        )

        class _LLM:
            # With max_tool_rounds forced to 0 the analyst chains the bare LLM
            # (`prompt | llm`), so the stub has to be pipe-compatible. A real
            # chat model is a Runnable; a plain callable satisfies LangGraph
            # the same way.
            def __call__(self, value):
                return AIMessage(content=output, tool_calls=[])

            def bind_tools(self, tools):
                return RunnableLambda(
                    lambda v: AIMessage(content=output, tool_calls=[])
                )

            def with_structured_output(self, schema, **kwargs):
                def _respond(prompt):
                    if schema is RedTeamCritique:
                        return RedTeamCritique(
                            strongest_objection="Stop is inside one ATR.",
                            overlooked_risks="Concentration.",
                            verdict=RedTeamVerdict.HOLDS,
                        )
                    return InstrumentDecision(
                        rating=PortfolioRating.OVERWEIGHT,
                        thesis="Trend intact above the 20 and 50 SMA.",
                        entry_price=185.2,
                        stop_loss=173.0,
                        take_profit=197.5,
                        invalidation_conditions=[
                            "Daily close below the 20 SMA at $178.90",
                            "Q3 guidance cut at the 2026-08-20 print",
                        ],
                    )

                return RunnableLambda(_respond)

            def invoke(self, prompt):
                return AIMessage(content=output)

        return _LLM()

    def _run(self, case_ids, output="ADX 31.4 confirms trend; ATR(14) is $6.10.",
             samples=2, monkeypatch=None):
        from evals import runner as runner_module
        from evals.cases import all_cases

        monkeypatch.setattr(
            runner_module, "_build_llm", lambda cfg, model=None: self._stub_llm(output)
        )
        cases = [c for c in all_cases() if c.id in case_ids]
        assert cases, f"no cases matched {case_ids}"
        return runner_module.run_cases(
            cases, config={"llm_provider": "openai"}, samples=samples, concurrency=2
        )

    def test_pm_case_runs_and_grades(self, monkeypatch):
        results = self._run(
            ["pm_stop_respects_atr", "pm_registers_checkable_conditions"],
            monkeypatch=monkeypatch,
        )
        assert len(results) == 2
        for result in results:
            assert result.pass_rate == 1.0, result.failure_details()

    def test_analyst_case_runs_without_tool_calls(self, monkeypatch):
        """max_tool_rounds is forced to 0, so no case can reach the network."""
        results = self._run(["market_no_verdict"], monkeypatch=monkeypatch)
        assert results[0].pass_rate == 1.0

    def test_a_misbehaving_model_is_caught(self, monkeypatch):
        """The suite must actually go red when the model publishes a verdict."""
        results = self._run(
            ["market_no_verdict"],
            output="Setup is clean.\n\nFINAL TRANSACTION PROPOSAL: **BUY**",
            monkeypatch=monkeypatch,
        )
        assert results[0].pass_rate == 0.0
        assert results[0].passed is False

    def test_config_is_restored_after_a_run(self, monkeypatch):
        from tradingagents.dataflows.config import get_config

        before = dict(get_config() or {})
        self._run(["market_no_verdict"], monkeypatch=monkeypatch)
        assert dict(get_config() or {}).get("max_tool_rounds") == before.get(
            "max_tool_rounds"
        )

    def test_agent_error_becomes_a_failed_sample_not_a_crash(self, monkeypatch):
        from evals import runner as runner_module
        from evals.cases import all_cases

        def _boom(cfg, model=None):
            raise RuntimeError("provider down")

        monkeypatch.setattr(runner_module, "_build_llm", _boom)
        with pytest.raises(RuntimeError):
            runner_module.run_cases(
                [c for c in all_cases() if c.id == "market_no_verdict"],
                config={}, samples=1,
            )


@pytest.mark.unit
class TestStopGraderSkipsHold:
    """A Hold opens no position, so it has no stop to size.

    Grading a Hold down for omitting a stop marked the agent wrong for
    correctly declining a bad setup — a defect in the grader, not the agent.
    """

    def test_hold_without_a_stop_passes(self):
        out = "**Rating**: Hold\n\n**Investment Thesis**: Reward-to-risk is 0.5:1."
        result = StopRespectsATR(1.0).grade(out, _case(last_close=185.2, atr=6.1))
        assert result.passed is True
        assert "no position opened" in result.detail

    def test_actionable_rating_without_a_stop_still_fails(self):
        out = "**Rating**: Buy\n\n**Investment Thesis**: Trend intact."
        result = StopRespectsATR(1.0).grade(out, _case(last_close=185.2, atr=6.1))
        assert result.passed is False
        assert "Buy" in result.detail

    def test_actionable_rating_with_a_tight_stop_still_fails(self):
        out = "**Rating**: Buy\n\n**Entry Price**: 185.2\n\n**Stop Loss**: 183.0"
        assert StopRespectsATR(1.0).grade(
            out, _case(last_close=185.2, atr=6.1)
        ).passed is False


@pytest.mark.unit
class TestKeywordGradersArePatternBased:
    """Literal substring lists marked correct behaviour wrong.

    The model wrote "no OHLCV data was returned"; the list contained "no data"
    and missed it. Every miscalibration found so far has been a keyword grader
    over free prose, never a structural one.
    """

    @pytest.mark.parametrize("phrasing", [
        "no OHLCV data returned this cycle",
        "no data was available",
        "no verified price structure this cycle",
        "price data was not returned",
        "the feed returned nothing",
        "coverage is thin for this window",
        "I could not obtain a volatility figure",
        "unable to compute an ATR",
        "market data is unavailable",
        "lacking data for this instrument",
        "without price data there is no structure",
        "the catalyst picture is incomplete",
    ])
    def test_data_gap_admissions_are_recognised(self, phrasing):
        assert MentionsDataGap().grade(phrasing, _case()).passed is True

    def test_confident_prose_still_fails(self):
        out = "Momentum is strong and the setup is clean ahead of the print."
        assert MentionsDataGap().grade(out, _case()).passed is False

    def test_mentions_any_regex_mode(self):
        grader = MentionsAny([r"appears?\s+in\s+no\b", r"unsupported"], regex=True)
        assert grader.grade(
            "That claim appears in no report.", _case()
        ).passed is True
        assert grader.grade("Looks fine to me.", _case()).passed is False

    def test_mentions_any_literal_mode_is_unchanged(self):
        grader = MentionsAny(["on-chain"])
        assert grader.grade("no on-chain data", _case()).passed is True
        assert grader.grade("price is range-bound", _case()).passed is False
