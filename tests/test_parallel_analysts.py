"""Tests for parallel analyst fan-out wiring in GraphSetup."""

from unittest.mock import MagicMock

import pytest

from tradingagents.graph.conditional_logic import ConditionalLogic
from tradingagents.graph.setup import GraphSetup

ANALYSTS = ["market", "social", "news", "fundamentals"]
ANALYST_NODES = [
    "Market Analyst",
    "Sentiment Analyst",
    "News Analyst",
    "Fundamentals Analyst",
]


def make_setup(concurrency_limit: int) -> GraphSetup:
    return GraphSetup(
        quick_thinking_llm=MagicMock(),
        deep_thinking_llm=MagicMock(),
        tool_nodes={key: MagicMock() for key in ANALYSTS},
        conditional_logic=ConditionalLogic(),
        analyst_concurrency_limit=concurrency_limit,
    )


@pytest.mark.unit
class TestParallelAnalystWiring:
    def test_parallel_graph_keeps_market_ahead_of_sentiment(self):
        workflow = make_setup(4).setup_graph(ANALYSTS)

        for node in ANALYST_NODES:
            assert node in workflow.nodes

        # Market alone from START so sentiment can read market_report.
        assert ("__start__", "Market Analyst") in workflow.edges
        assert ("__start__", "Sentiment Analyst") not in workflow.edges
        assert ("__start__", "News Analyst") not in workflow.edges
        assert ("__start__", "Fundamentals Analyst") not in workflow.edges

        # Tool/clear nodes live inside the analyst subgraphs, not the parent
        assert "tools_market" not in workflow.nodes
        assert "Msg Clear Market" not in workflow.nodes

        # Compiles cleanly (validates the barrier join into Bull Researcher)
        workflow.compile()

    def test_sequential_graph_unchanged_when_limit_is_one(self):
        workflow = make_setup(1).setup_graph(ANALYSTS)

        # Sequential wiring keeps explicit tool and msg-clear nodes
        assert "tools_market" in workflow.nodes
        assert "Msg Clear Market" in workflow.nodes
        assert ("__start__", "Market Analyst") in workflow.edges
        # Only the first analyst hangs off START
        assert ("__start__", "Sentiment Analyst") not in workflow.edges
        assert ("Msg Clear Market", "Sentiment Analyst") in workflow.edges

        workflow.compile()

    def test_two_wave_graph_compiles(self):
        workflow = make_setup(2).setup_graph(ANALYSTS)

        # Wave 1 is market alone; wave 2 is social+news; wave 3 fundamentals
        assert ("__start__", "Market Analyst") in workflow.edges
        assert ("__start__", "Sentiment Analyst") not in workflow.edges
        assert ("__start__", "News Analyst") not in workflow.edges

        workflow.compile()
