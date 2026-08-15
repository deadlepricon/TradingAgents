"""Tests for HedgeFundManager prompt construction and risk rules."""

from unittest.mock import MagicMock

import pytest

from hedge_fund.manager import (
    HedgeFundManager,
    ManagerDecision,
    Order,
    _parse_decision_json,
)


@pytest.mark.unit
class TestManagerPromptPrices:
    def test_build_prompt_includes_watchlist_prices(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        prompt = manager._build_prompt(
            snapshot={
                "total_value": 100_000.0,
                "cash": 100_000.0,
                "realized_pnl": 0.0,
                "positions": {},
                "short_positions": {},
            },
            signals={
                "BTC-USD": {
                    "rating": "Hold",
                    "thesis": "Stay flat.",
                    "market_report": "",
                    "fundamentals_report": "",
                    "sentiment_report": "",
                    "news_report": "",
                    "investment_plan": "",
                    "trader_plan": "",
                }
            },
            trade_date="2026-06-09",
            current_prices={"BTC-USD": 63079.12},
        )
        assert "### Watchlist Market Prices" in prompt
        assert "BTC-USD: $63,079.12" in prompt
        assert "**Current Price**: $63,079.12" in prompt

    def test_format_price_handles_small_and_missing(self):
        assert HedgeFundManager._format_price(None) == "N/A"
        assert HedgeFundManager._format_price(0.0543) == "$0.0543"
        assert HedgeFundManager._format_price(189.5) == "$189.50"


@pytest.mark.unit
class TestManagerRiskRules:
    def test_blocks_discretionary_sell_on_protected_long(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        decision = ManagerDecision(
            overall_thesis="Exit losers",
            market_outlook="Bearish",
            orders=[
                Order(
                    ticker="BTC-USD",
                    action="sell",
                    reasoning="Cut losses now",
                    pct_of_portfolio=None,
                )
            ],
        )
        snapshot = {
            "total_value": 100_000.0,
            "cash": 50_000.0,
            "positions": {
                "BTC-USD": {
                    "market_value": 25_000.0,
                    "plan": {
                        "stop_loss": 57_000.0,
                        "take_profit": 65_000.0,
                        "entry_reason": "Bearish bounce play",
                    },
                }
            },
            "short_positions": {},
        }
        result = manager._apply_risk_rules(decision, snapshot)
        assert result.orders[0].action == "hold"
        assert "no invalidation conditions were registered" in result.orders[0].reasoning

    def test_blocks_discretionary_cover_on_protected_short(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        decision = ManagerDecision(
            overall_thesis="Cover shorts",
            market_outlook="Bullish",
            orders=[
                Order(
                    ticker="BTC-USD",
                    action="cover",
                    reasoning="Signal turned bullish",
                    pct_of_portfolio=None,
                )
            ],
        )
        snapshot = {
            "total_value": 100_000.0,
            "cash": 50_000.0,
            "positions": {},
            "short_positions": {
                "BTC-USD": {
                    "liability": 20_000.0,
                    "plan": {
                        "stop_loss": 63_000.0,
                        "take_profit": 51_000.0,
                        "entry_reason": "Bearish trend",
                    },
                }
            },
        }
        result = manager._apply_risk_rules(decision, snapshot)
        assert result.orders[0].action == "hold"
        assert "no invalidation conditions were registered" in result.orders[0].reasoning

    def test_prompt_shows_protected_position_rules(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        prompt = manager._build_prompt(
            snapshot={
                "total_value": 100_000.0,
                "cash": 50_000.0,
                "realized_pnl": -5000.0,
                "positions": {
                    "BTC-USD": {
                        "shares": 0.1,
                        "avg_cost": 60_000.0,
                        "current_price": 59_000.0,
                        "market_value": 5_900.0,
                        "unrealized_pnl": -100.0,
                        "unrealized_pct": -1.67,
                        "plan": {
                            "stop_loss": 57_000.0,
                            "take_profit": 65_000.0,
                            "entry_reason": "Wait for bounce",
                        },
                    }
                },
                "short_positions": {},
            },
            signals={},
            trade_date="2026-06-09",
        )
        assert "PROTECTED" in prompt
        assert "cannot be selled at all" in prompt or "no discretionary" in prompt.lower()
        assert "57,000" in prompt


@pytest.mark.unit
class TestManagerStructuredFallback:
    def test_parse_decision_json_from_fenced_block(self):
        raw = """```json
{
  "orders": [
    {"ticker": "NVDA", "action": "buy", "pct_of_portfolio": 10, "reasoning": "Strong AI demand"}
  ],
  "overall_thesis": "Add NVDA exposure.",
  "market_outlook": "Risk-on tech leadership."
}
```"""
        decision = _parse_decision_json(raw)
        assert decision.orders[0].ticker == "NVDA"
        assert decision.orders[0].action == "buy"
        assert decision.overall_thesis == "Add NVDA exposure."

    def test_invoke_decision_falls_back_when_structured_returns_none(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        structured = MagicMock()
        structured.invoke.return_value = None
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        llm.invoke.return_value = MagicMock(
            content=(
                '{"orders":[{"ticker":"AAPL","action":"hold","reasoning":"Wait"}],'
                '"overall_thesis":"Stay patient.","market_outlook":"Mixed."}'
            )
        )
        manager._llm = llm

        decision = manager._invoke_decision("prompt")
        assert decision.orders[0].action == "hold"
        assert decision.overall_thesis == "Stay patient."
        llm.invoke.assert_called_once()

    def test_decide_uses_fallback_instead_of_hold_all_on_none(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        structured = MagicMock()
        structured.invoke.return_value = None
        llm = MagicMock()
        llm.with_structured_output.return_value = structured
        llm.invoke.return_value = MagicMock(
            content=(
                '{"orders":[{"ticker":"BTC-USD","action":"hold","reasoning":"Flat"}],'
                '"overall_thesis":"No changes.","market_outlook":"Calm."}'
            )
        )
        manager._llm = llm

        decision = manager.decide(
            portfolio_snapshot={
                "total_value": 100_000.0,
                "cash": 100_000.0,
                "realized_pnl": 0.0,
                "positions": {},
                "short_positions": {},
            },
            signals={"BTC-USD": {"rating": "Hold", "thesis": "Flat"}},
            trade_date="2026-06-15",
        )
        assert decision.overall_thesis == "No changes."
        assert decision.orders[0].ticker == "BTC-USD"


@pytest.mark.unit
class TestManagerGrossShortCap:
    def test_caps_short_when_gross_near_limit(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        decision = ManagerDecision(
            overall_thesis="Short more",
            market_outlook="Bearish",
            orders=[
                Order(
                    ticker="ETH-USD",
                    action="short",
                    pct_of_portfolio=25.0,
                    reasoning="Add short",
                )
            ],
        )
        snapshot = {
            "total_value": 100_000.0,
            "cash": 200_000.0,
            "total_short_liability": 90_000.0,
            "positions": {},
            "short_positions": {
                "BTC-USD": {"liability": 90_000.0},
            },
        }
        cleaned = manager._apply_risk_rules(decision, snapshot)
        assert cleaned.orders[0].action == "short"
        # Only ~10% headroom under 100% gross cap
        assert cleaned.orders[0].pct_of_portfolio == pytest.approx(10.0)

    def test_holds_short_when_gross_at_cap(self):
        manager = HedgeFundManager.__new__(HedgeFundManager)
        decision = ManagerDecision(
            overall_thesis="Short more",
            market_outlook="Bearish",
            orders=[
                Order(
                    ticker="ETH-USD",
                    action="short",
                    pct_of_portfolio=10.0,
                    reasoning="Add short",
                )
            ],
        )
        snapshot = {
            "total_value": 100_000.0,
            "cash": 200_000.0,
            "total_short_liability": 100_000.0,
            "positions": {},
            "short_positions": {
                "BTC-USD": {"liability": 100_000.0},
            },
        }
        cleaned = manager._apply_risk_rules(decision, snapshot)
        assert cleaned.orders[0].action == "hold"
        assert "Gross short" in cleaned.orders[0].reasoning
