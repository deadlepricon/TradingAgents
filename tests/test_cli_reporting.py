"""Tests for the CLI's report writing and rendering.

The CLI was the least-covered surface of the agent merge: it had 51 references
to the old eleven-agent cast and no tests at all. That gap hid a real defect —
``save_report_to_disk`` and ``display_complete_report`` read the final decision
only through ``risk_debate_state["judge_decision"]``, which the merged graph
never populates, so a CLI run produced a report containing no decision.

These tests cover both graph shapes, since a replayed state or an older saved
run still has to render.
"""

from __future__ import annotations

import pytest

from cli.main import MessageBuffer, display_complete_report, save_report_to_disk


def _merged_state() -> dict:
    """A final state as produced by the current merged graph."""
    return {
        "company_of_interest": "NVDA",
        "trade_date": "2026-08-14",
        "market_report": "ADX 31.4 confirms trend. ATR(14) $6.10.",
        "sentiment_report": "**Overall Sentiment:** **Mildly Bullish** (6.2/10)",
        "catalyst_report": "Earnings 2026-08-20 inside the window.",
        "draft_decision": "**Rating**: Overweight\n\n**Stop Loss**: 173.0",
        "red_team_critique": "**Verdict**: thesis_holds\n\nStop is survivable.",
        "final_trade_decision": "**Rating**: Overweight\n\n**Stop Loss**: 173.0",
        "trader_investment_plan": "**Rating**: Overweight\n\n**Stop Loss**: 173.0",
        "investment_plan": "**Rating**: Overweight",
        "news_report": "",
        "fundamentals_report": "",
    }


def _legacy_state() -> dict:
    """A final state as produced by the superseded eleven-agent graph."""
    return {
        "company_of_interest": "NVDA",
        "trade_date": "2026-08-14",
        "market_report": "ADX 31.4.",
        "sentiment_report": "Mildly bullish.",
        "news_report": "Supplier raised guidance.",
        "fundamentals_report": "Gross margin 74.2%.",
        "trader_investment_plan": "**Action**: Buy",
        "investment_debate_state": {
            "bull_history": "Bull Analyst: demand is accelerating.",
            "bear_history": "Bear Analyst: margins are peaking.",
            "judge_decision": "**Recommendation**: Overweight",
        },
        "risk_debate_state": {
            "aggressive_history": "Aggressive Analyst: size it up.",
            "conservative_history": "Conservative Analyst: halve it.",
            "neutral_history": "Neutral Analyst: split the difference.",
            "judge_decision": "**Rating**: Hold",
        },
    }


@pytest.mark.unit
class TestSaveMergedGraphReport:
    def test_final_decision_reaches_the_saved_report(self, tmp_path):
        """The regression: the merged graph's decision was being dropped."""
        path = save_report_to_disk(_merged_state(), "NVDA", tmp_path)
        report = path.read_text(encoding="utf-8")
        assert "Portfolio Manager — Final Decision" in report
        assert "**Stop Loss**: 173.0" in report

    def test_catalyst_report_is_saved(self, tmp_path):
        save_report_to_disk(_merged_state(), "NVDA", tmp_path)
        catalyst = tmp_path / "1_analysts" / "catalyst.md"
        assert catalyst.exists()
        assert "Earnings 2026-08-20" in catalyst.read_text(encoding="utf-8")

    def test_decision_chain_files_are_written(self, tmp_path):
        save_report_to_disk(_merged_state(), "NVDA", tmp_path)
        decision_dir = tmp_path / "2_decision"
        assert (decision_dir / "draft.md").exists()
        assert (decision_dir / "red_team.md").exists()
        assert (decision_dir / "final.md").exists()

    def test_report_names_the_current_cast(self, tmp_path):
        path = save_report_to_disk(_merged_state(), "NVDA", tmp_path)
        report = path.read_text(encoding="utf-8")
        assert "Catalyst Analyst" in report
        assert "Instrument PM" in report
        assert "Red Team Critique" in report

    def test_no_stale_sections_for_a_merged_state(self, tmp_path):
        path = save_report_to_disk(_merged_state(), "NVDA", tmp_path)
        report = path.read_text(encoding="utf-8")
        assert "Bull Researcher" not in report
        assert "Aggressive Analyst" not in report
        assert not (tmp_path / "2_research").exists()
        assert not (tmp_path / "4_risk").exists()


@pytest.mark.unit
class TestSaveLegacyReport:
    def test_legacy_state_still_renders_fully(self, tmp_path):
        path = save_report_to_disk(_legacy_state(), "NVDA", tmp_path)
        report = path.read_text(encoding="utf-8")
        assert "Bull Researcher" in report
        assert "Aggressive Analyst" in report
        assert "Portfolio Manager" in report

    def test_legacy_directories_are_written(self, tmp_path):
        save_report_to_disk(_legacy_state(), "NVDA", tmp_path)
        assert (tmp_path / "2_research" / "bull.md").exists()
        assert (tmp_path / "4_risk" / "aggressive.md").exists()
        assert (tmp_path / "5_portfolio" / "decision.md").exists()

    def test_legacy_state_has_no_empty_decision_section(self, tmp_path):
        path = save_report_to_disk(_legacy_state(), "NVDA", tmp_path)
        assert "## II. Decision" not in path.read_text(encoding="utf-8")


@pytest.mark.unit
class TestDisplayCompleteReport:
    def test_merged_state_displays_without_error(self, capsys):
        display_complete_report(_merged_state())
        out = capsys.readouterr().out
        assert "Catalyst Analyst" in out
        assert "Final Decision" in out

    def test_legacy_state_displays_without_error(self, capsys):
        display_complete_report(_legacy_state())
        out = capsys.readouterr().out
        assert "Bull Researcher" in out

    def test_empty_state_does_not_crash(self, capsys):
        display_complete_report({})
        assert "Complete Analysis Report" in capsys.readouterr().out


@pytest.mark.unit
class TestMessageBuffer:
    def test_report_sections_cover_the_current_cast(self):
        sections = MessageBuffer.REPORT_SECTIONS
        for key in ("market_report", "sentiment_report", "catalyst_report",
                    "draft_decision", "red_team_critique", "final_trade_decision"):
            assert key in sections

    def test_finalizing_agents_exist_in_the_agent_tables(self):
        """A finalizing agent absent from the status table never shows progress."""
        known = set(MessageBuffer.ANALYST_MAPPING.values())
        for agents in MessageBuffer.FIXED_AGENTS.values():
            known.update(agents)
        for _, (_, finalizer) in MessageBuffer.REPORT_SECTIONS.items():
            assert finalizer in known, f"{finalizer} is not in any agent table"

    def test_final_report_includes_the_decision_chain(self):
        buffer = MessageBuffer()
        buffer.init_for_analysis(["market", "social", "catalyst"])
        buffer.update_report_section("market_report", "market body")
        buffer.update_report_section("catalyst_report", "catalyst body")
        buffer.update_report_section("draft_decision", "**Rating**: Buy")
        buffer.update_report_section("red_team_critique", "**Verdict**: thesis_holds")
        buffer.update_report_section("final_trade_decision", "**Rating**: Overweight")
        report = buffer.final_report
        assert "Catalyst Analysis" in report
        assert "Instrument PM — Draft Decision" in report
        assert "Red Team Critique" in report

    def test_analyst_statuses_advance_to_the_decision_chain(self):
        import cli.main as cli_main

        buffer = MessageBuffer()
        buffer.init_for_analysis(["market", "social", "catalyst"])

        original = cli_main.message_buffer
        cli_main.message_buffer = buffer
        try:
            cli_main.update_analyst_statuses(buffer, {
                "market_report": "m",
                "sentiment_report": "s",
                "catalyst_report": "c",
            })
        finally:
            cli_main.message_buffer = original

        assert buffer.agent_status["Catalyst Analyst"] == "completed"
        assert buffer.agent_status["Instrument PM"] == "in_progress"
