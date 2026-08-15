"""End-to-end shape tests for the merged graph.

Runs the whole pipeline with fake models. These are the tests that would have
caught the wiring mistakes the merge could plausibly introduce: a node writing
a key nobody reads, a dropped edge leaving the decision chain unreachable, or
the final decision failing to land where the memory log and position plans
look for it.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from tradingagents.graph.analyst_execution import (
    DEFAULT_ANALYSTS,
    build_analyst_execution_plan,
    build_analyst_waves,
)


def _compiled_graph(concurrency=4, selected=None):
    from tradingagents.graph.conditional_logic import ConditionalLogic
    from tradingagents.graph.setup import GraphSetup
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    shell = TradingAgentsGraph.__new__(TradingAgentsGraph)
    tool_nodes = TradingAgentsGraph._create_tool_nodes(shell)
    setup = GraphSetup(
        MagicMock(), MagicMock(), tool_nodes, ConditionalLogic(),
        analyst_concurrency_limit=concurrency,
    )
    workflow = (
        setup.setup_graph() if selected is None else setup.setup_graph(selected)
    )
    return workflow.compile()


@pytest.mark.unit
class TestGraphTopology:
    def test_default_roster_is_three_analysts_and_three_decision_nodes(self):
        nodes = set(_compiled_graph().get_graph().nodes)
        assert {
            "Market Analyst", "Sentiment Analyst", "Catalyst Analyst",
            "Instrument PM", "Red Team", "Portfolio Manager",
        } <= nodes

    def test_superseded_agents_are_not_wired(self):
        nodes = set(_compiled_graph().get_graph().nodes)
        for gone in (
            "Bull Researcher", "Bear Researcher", "Research Manager", "Trader",
            "Aggressive Analyst", "Conservative Analyst", "Neutral Analyst",
        ):
            assert gone not in nodes

    @pytest.mark.parametrize("concurrency", [1, 4])
    def test_compiles_at_either_concurrency(self, concurrency):
        assert _compiled_graph(concurrency=concurrency) is not None

    def test_legacy_analyst_selection_still_builds(self):
        """A saved config naming the old split analysts must not crash."""
        nodes = set(
            _compiled_graph(selected=["market", "social", "news", "fundamentals"])
            .get_graph()
            .nodes
        )
        assert "News Analyst" in nodes
        assert "Fundamentals Analyst" in nodes
        assert "Instrument PM" in nodes

    def test_market_runs_before_sentiment_so_it_can_cite_the_market_report(self):
        plan = build_analyst_execution_plan(DEFAULT_ANALYSTS, concurrency_limit=4)
        waves = build_analyst_waves(plan)
        assert [s.key for s in waves[0]] == ["market"]
        assert {s.key for s in waves[1]} == {"social", "catalyst"}


@pytest.mark.unit
class TestFullGraphRun:
    """Drive the compiled graph with fake models and inspect the final state."""

    def _run(self, asset_type="stock"):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        from tradingagents.agents.schemas import (
            InstrumentDecision,
            PortfolioRating,
            RedTeamCritique,
            RedTeamVerdict,
            SentimentBand,
            SentimentReport,
        )
        from tradingagents.graph.propagation import Propagator

        calls = []

        class FakeLLM:
            """Returns whatever the currently-bound schema requires."""

            def bind_tools(self, tools):
                return RunnableLambda(
                    lambda v: AIMessage(content="analyst report", tool_calls=[])
                )

            def with_structured_output(self, schema, **kwargs):
                def _respond(prompt):
                    calls.append(schema.__name__)
                    if schema is InstrumentDecision:
                        return InstrumentDecision(
                            rating=PortfolioRating.BUY,
                            thesis="Trend intact.",
                            entry_price=185.0,
                            stop_loss=175.4,
                            take_profit=201.0,
                        )
                    if schema is RedTeamCritique:
                        return RedTeamCritique(
                            strongest_objection="Guidance is stale.",
                            overlooked_risks="Concentration.",
                            verdict=RedTeamVerdict.HOLDS,
                        )
                    return SentimentReport(
                        overall_band=SentimentBand.MILDLY_BULLISH,
                        overall_score=6.0,
                        confidence="medium",
                        narrative="Retail constructive.",
                    )

                return RunnableLambda(_respond)

            def invoke(self, prompt):
                return AIMessage(content="freetext")

        fake = FakeLLM()
        from tradingagents.graph.conditional_logic import ConditionalLogic
        from tradingagents.graph.setup import GraphSetup
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        shell = TradingAgentsGraph.__new__(TradingAgentsGraph)
        tool_nodes = TradingAgentsGraph._create_tool_nodes(shell)
        setup = GraphSetup(
            fake, fake, tool_nodes, ConditionalLogic(), analyst_concurrency_limit=4
        )
        graph = setup.setup_graph().compile()

        # The sentiment analyst pre-fetches live social data; stub the pipeline.
        with patch(
            "tradingagents.agents.analysts.sentiment_analyst.run_sentiment_pipeline",
            return_value={},
        ):
            state = Propagator().create_initial_state(
                "NVDA", "2026-08-14", asset_type=asset_type,
                ticker_brief="## Desk context\n\nATR(14): $4.82",
                risk_report="### Portfolio risk position (computed)",
            )
            final = graph.invoke(state, **Propagator().get_graph_args())
        return final, calls

    def test_every_analyst_report_is_populated(self):
        final, _ = self._run()
        assert final["market_report"]
        assert final["sentiment_report"]
        assert final["catalyst_report"]

    def test_decision_chain_runs_draft_then_critique_then_final(self):
        final, calls = self._run()
        decision_calls = [
            c for c in calls if c in ("InstrumentDecision", "RedTeamCritique")
        ]
        assert decision_calls == [
            "InstrumentDecision", "RedTeamCritique", "InstrumentDecision",
        ]
        assert final["draft_decision"]
        assert final["red_team_critique"]
        assert final["final_trade_decision"]

    def test_decision_layer_costs_three_calls_not_eight(self):
        """The merge's headline saving: 8 decision-layer calls collapse to 3."""
        _, calls = self._run()
        decision_calls = [
            c for c in calls if c in ("InstrumentDecision", "RedTeamCritique")
        ]
        assert len(decision_calls) == 3

    def test_final_decision_is_rating_parseable(self):
        """The memory log tags entries with this and trade_rules reads the levels."""
        from tradingagents.agents.utils.rating import parse_rating

        final, _ = self._run()
        assert parse_rating(final["final_trade_decision"]) == "Buy"
        assert "**Stop Loss**: 175.4" in final["final_trade_decision"]

    def test_position_plan_can_be_built_from_the_final_decision(self):
        """The end-to-end contract: agent output -> live automatic exit levels."""
        from hedge_fund.trade_rules import build_position_plan

        final, _ = self._run()
        plan = build_position_plan(
            ticker="NVDA", side="long", entry_price=185.0,
            rating="Buy",
            trader_plan=final["trader_investment_plan"],
            thesis=final["final_trade_decision"],
        )
        assert plan.stop_loss == pytest.approx(175.4)

    def test_crypto_runs_the_same_pipeline(self):
        final, calls = self._run(asset_type="crypto")
        assert final["catalyst_report"]
        assert final["final_trade_decision"]
        assert calls.count("InstrumentDecision") == 2
