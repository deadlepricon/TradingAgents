"""Tests for the deterministic portfolio risk report.

This replaces three LLM calls that argued about risk without being able to see
cash, exposure, or concentration. The numbers must be right, and the crude
correlation heuristic must be labelled as crude.
"""

from __future__ import annotations

import pytest

from tradingagents.agents.utils.risk_report import build_risk_report


def _snapshot(**overrides):
    snap = {
        "total_value": 100_000.0,
        "cash": 40_000.0,
        "realized_pnl": 2_500.0,
        "total_short_liability": 0.0,
        "positions": {},
        "short_positions": {},
    }
    snap.update(overrides)
    return snap


@pytest.mark.unit
class TestRiskReport:
    def test_empty_portfolio_renders_nothing(self):
        assert build_risk_report({}) == ""
        assert build_risk_report(_snapshot(total_value=0.0)) == ""

    def test_reports_cash_and_exposure(self):
        text = build_risk_report(
            _snapshot(
                positions={"NVDA": {"market_value": 20_000.0, "unrealized_pct": 3.0}},
            )
        )
        assert "Cash: $40,000.00 (40.0%)" in text
        assert "Gross exposure: 20.0%" in text
        assert "Net exposure: +20.0%" in text

    def test_net_exposure_nets_shorts_against_longs(self):
        text = build_risk_report(
            _snapshot(
                positions={"NVDA": {"market_value": 30_000.0}},
                short_positions={"TSLA": {"liability": 10_000.0}},
                total_short_liability=10_000.0,
            )
        )
        assert "Gross exposure: 40.0%" in text
        assert "Net exposure: +20.0%" in text

    def test_flags_positions_underwater_past_the_threshold(self):
        text = build_risk_report(
            _snapshot(
                positions={
                    "NVDA": {"market_value": 10_000.0, "unrealized_pct": -8.0},
                    "AAPL": {"market_value": 10_000.0, "unrealized_pct": -1.0},
                },
            )
        )
        assert "more than 5% underwater: NVDA" in text
        assert "AAPL" not in text.split("underwater:")[1].split("\n")[0]

    def test_warns_when_a_position_nears_the_size_cap(self):
        text = build_risk_report(
            _snapshot(positions={"NVDA": {"market_value": 24_000.0}}),
            max_position_pct=25.0,
        )
        assert "Largest single position: NVDA at 24.0%" in text
        assert "within 10% of the 25% single-position cap" in text

    def test_warns_when_one_asset_class_dominates(self):
        """A four-position book that is four ways long the same trade."""
        text = build_risk_report(
            _snapshot(
                positions={
                    "BTC-USD": {"market_value": 15_000.0},
                    "ETH-USD": {"market_value": 15_000.0},
                    "SOL-USD": {"market_value": 10_000.0},
                    "NVDA": {"market_value": 5_000.0},
                },
            )
        )
        assert "single asset class (crypto)" in text
        assert "less diversified than the position count suggests" in text

    def test_no_concentration_warning_for_a_mixed_book(self):
        text = build_risk_report(
            _snapshot(
                positions={
                    "BTC-USD": {"market_value": 10_000.0},
                    "NVDA": {"market_value": 10_000.0},
                },
            )
        )
        assert "single asset class" not in text

    def test_warns_near_the_gross_short_cap(self):
        text = build_risk_report(
            _snapshot(
                short_positions={"TSLA": {"liability": 95_000.0}},
                total_short_liability=95_000.0,
            ),
            max_gross_short_pct=1.0,
        )
        assert "Gross short: 95.0% of a 100% cap" in text
        assert "near the gross short cap" in text

    def test_labels_the_correlation_heuristic_as_crude(self):
        """It must not be read as a real risk measurement."""
        text = build_risk_report(
            _snapshot(positions={"NVDA": {"market_value": 10_000.0}})
        )
        assert "crude asset-class heuristic" in text
        assert "not as a risk measurement" in text
