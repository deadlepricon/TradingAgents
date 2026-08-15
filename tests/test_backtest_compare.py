"""Tests for the backtest A/B comparator.

The comparator's job is as much to *refuse* a conclusion as to draw one. A
tool that reports "after is better" off twelve noisy trading days is worse
than no tool, because it launders luck into evidence. Most of these tests pin
the refusal paths.
"""

from __future__ import annotations

import json

import pytest

from backtest.compare import RunSummary, compare, paired_day_returns


def _report(tmp_path, name, *, returns, total=5.0, drawdown=-3.0,
            accuracy=None, ratings=None, ticker="NVDA"):
    """Write a backtest_report.json and return its path."""
    directory = tmp_path / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "backtest_report.json"
    path.write_text(json.dumps({
        "ticker": ticker,
        "n_days": len(returns),
        "model": "deepseek-v4-flash",
        "analysts": ["market", "catalyst"],
        "total_return_pct": total,
        "max_drawdown_pct": drawdown,
        "accuracy": accuracy or {"overall": 0.6, "long": 0.6, "short": 0.5},
        "rating_counts": ratings or {"Buy": 3, "Hold": 2},
        "day_results": [
            {
                "trade_date": day,
                "raw_return": value,
                "correct": None if value is None else value > 0,
            }
            for day, value in returns.items()
        ],
    }), encoding="utf-8")
    return path


def _days(n, value, start=1):
    return {f"2026-06-{i:02d}": value for i in range(start, start + n)}


@pytest.mark.unit
class TestRunSummary:
    def test_loads_the_comparable_facts(self, tmp_path):
        path = _report(tmp_path, "before", returns=_days(3, 0.01))
        summary = RunSummary.load(path)
        assert summary.ticker == "NVDA"
        assert summary.total_return_pct == 5.0
        assert summary.scored_days == 3

    def test_unscored_days_are_not_counted(self, tmp_path):
        path = _report(tmp_path, "before", returns={"2026-06-01": None})
        assert RunSummary.load(path).scored_days == 0


@pytest.mark.unit
class TestPairing:
    def test_only_days_both_runs_scored_are_paired(self, tmp_path):
        before = RunSummary.load(_report(
            tmp_path, "b", returns={"2026-06-01": 0.01, "2026-06-02": 0.02}))
        after = RunSummary.load(_report(
            tmp_path, "a", returns={"2026-06-02": 0.03, "2026-06-03": 0.04}))
        pairs = paired_day_returns(before, after)
        assert [d for d, _, _ in pairs] == ["2026-06-02"]

    def test_a_day_missing_a_return_is_not_paired(self, tmp_path):
        before = RunSummary.load(_report(
            tmp_path, "b", returns={"2026-06-01": None, "2026-06-02": 0.02}))
        after = RunSummary.load(_report(
            tmp_path, "a", returns={"2026-06-01": 0.01, "2026-06-02": 0.02}))
        assert len(paired_day_returns(before, after)) == 1


@pytest.mark.unit
class TestVerdictRefusals:
    """The comparator must decline to call a winner it cannot support."""

    def test_no_overlap_is_inconclusive(self, tmp_path):
        before = RunSummary.load(_report(
            tmp_path, "b", returns={"2026-06-01": 0.01}))
        after = RunSummary.load(_report(
            tmp_path, "a", returns={"2026-07-01": 0.09}))
        text = compare(before, after)
        assert "INCONCLUSIVE" in text
        assert "nothing is comparable" in text

    def test_small_sample_is_inconclusive_even_with_a_big_gap(self, tmp_path):
        """A large return difference over few days is still luck."""
        before = RunSummary.load(_report(
            tmp_path, "b", returns=_days(10, 0.001), total=1.0))
        after = RunSummary.load(_report(
            tmp_path, "a", returns=_days(10, 0.05), total=50.0))
        text = compare(before, after)
        assert "INCONCLUSIVE" in text
        assert "below the 30-day minimum" in text
        assert "not distinguishable from luck" in text

    def test_min_days_is_configurable(self, tmp_path):
        before = RunSummary.load(_report(tmp_path, "b", returns=_days(10, 0.001)))
        after = RunSummary.load(_report(tmp_path, "a", returns=_days(10, 0.002)))
        assert "INCONCLUSIVE" not in compare(before, after, min_days=5)

    def test_tiny_effect_reports_no_clear_difference(self, tmp_path):
        import random

        rng = random.Random(7)
        before_returns = {f"2026-06-{i:02d}": rng.gauss(0, 0.02) for i in range(1, 41)}
        after_returns = {
            day: value + rng.gauss(0, 0.02) * 0.01
            for day, value in before_returns.items()
        }
        before = RunSummary.load(_report(tmp_path, "b", returns=before_returns))
        after = RunSummary.load(_report(tmp_path, "a", returns=after_returns))
        text = compare(before, after)
        assert "NO CLEAR DIFFERENCE" in text


@pytest.mark.unit
class TestVerdictLeans:
    def test_consistent_improvement_leans_better_but_hedges(self, tmp_path):
        before = RunSummary.load(_report(tmp_path, "b", returns=_days(40, 0.001)))
        after = RunSummary.load(_report(tmp_path, "a", returns=_days(40, 0.02)))
        text = compare(before, after)
        assert "LEANS BETTER" in text
        assert "suggestive, not conclusive" in text

    def test_consistent_degradation_leans_worse(self, tmp_path):
        before = RunSummary.load(_report(tmp_path, "b", returns=_days(40, 0.02)))
        after = RunSummary.load(_report(tmp_path, "a", returns=_days(40, 0.001)))
        assert "LEANS WORSE" in compare(before, after)


@pytest.mark.unit
class TestReporting:
    def test_mismatched_tickers_are_flagged(self, tmp_path):
        before = RunSummary.load(_report(
            tmp_path, "b", returns=_days(3, 0.01), ticker="NVDA"))
        after = RunSummary.load(_report(
            tmp_path, "a", returns=_days(3, 0.01), ticker="AAPL"))
        text = compare(before, after)
        assert "different tickers" in text
        assert "not comparable" in text

    def test_hold_count_shift_is_called_out_as_exposure(self, tmp_path):
        """Trading more is a different pipeline, not a better one."""
        before = RunSummary.load(_report(
            tmp_path, "b", returns=_days(3, 0.01), ratings={"Buy": 1, "Hold": 9}))
        after = RunSummary.load(_report(
            tmp_path, "a", returns=_days(3, 0.01), ratings={"Buy": 9, "Hold": 1}))
        text = compare(before, after)
        assert "Hold count moved" in text
        assert "exposure" in text

    def test_effect_size_is_not_presented_as_significance(self, tmp_path):
        before = RunSummary.load(_report(tmp_path, "b", returns=_days(40, 0.001)))
        after = RunSummary.load(_report(tmp_path, "a", returns=_days(40, 0.02)))
        text = compare(before, after)
        assert "not a significance test" in text
        assert "p-value" not in text.lower()

    def test_headline_metrics_are_shown(self, tmp_path):
        before = RunSummary.load(_report(
            tmp_path, "b", returns=_days(3, 0.01), total=5.0, drawdown=-3.0))
        after = RunSummary.load(_report(
            tmp_path, "a", returns=_days(3, 0.02), total=8.0, drawdown=-2.0))
        text = compare(before, after)
        assert "total return" in text
        assert "max drawdown" in text
        assert "accuracy (overall)" in text


@pytest.mark.unit
class TestCLI:
    def test_missing_file_exits_nonzero(self, tmp_path, capsys):
        from backtest.compare import main

        existing = _report(tmp_path, "b", returns=_days(3, 0.01))
        assert main([str(existing), str(tmp_path / "nope.json")]) == 2

    def test_happy_path_prints_and_exits_zero(self, tmp_path, capsys):
        from backtest.compare import main

        before = _report(tmp_path, "b", returns=_days(3, 0.01))
        after = _report(tmp_path, "a", returns=_days(3, 0.02))
        assert main([str(before), str(after)]) == 0
        assert "Backtest comparison" in capsys.readouterr().out
