"""Tests for HedgeFundManager prompt construction."""

import pytest

from hedge_fund.manager import HedgeFundManager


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
