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
