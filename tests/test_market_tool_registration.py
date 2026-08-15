"""Ensure market analyst bind_tools stays in sync with the market ToolNode."""

import pytest


@pytest.mark.unit
class TestMarketToolRegistration:
    def test_verified_snapshot_registered_on_market_tool_node(self):
        from tradingagents.agents.utils.agent_utils import (
            get_indicators,
            get_stock_data,
            get_verified_market_snapshot,
        )
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        nodes = TradingAgentsGraph._create_tool_nodes(graph)
        market_tools = nodes["market"].tools_by_name

        assert get_stock_data.name in market_tools
        assert get_indicators.name in market_tools
        assert get_verified_market_snapshot.name in market_tools

    def test_news_tool_node_covers_every_tool_the_news_analyst_binds(self):
        """A tool the analyst binds but the ToolNode lacks fails at run time.

        The inverse also mattered: get_insider_transactions sat on this
        ToolNode while missing from the analyst's bind_tools list, so it was
        registered, never offered to the model, and unreachable from anywhere
        in the graph.
        """
        from unittest.mock import MagicMock

        from tradingagents.agents.analysts.news_analyst import create_news_analyst
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        news_tools = set(TradingAgentsGraph._create_tool_nodes(graph)["news"].tools_by_name)

        bound = {}
        llm = MagicMock()
        llm.bind_tools.side_effect = lambda tools: bound.setdefault(
            "names", {t.name for t in tools}
        ) and MagicMock()
        try:
            create_news_analyst(llm)({
                "company_of_interest": "NVDA",
                "trade_date": "2026-08-14",
                "asset_type": "stock",
                "instrument_context": "ticker NVDA",
                "messages": [("human", "NVDA")],
            })
        except Exception:
            pass  # only the bind_tools call matters here

        assert bound["names"] <= news_tools, (
            f"analyst binds tools missing from the news ToolNode: "
            f"{bound['names'] - news_tools}"
        )
        assert "get_insider_transactions" in bound["names"]
