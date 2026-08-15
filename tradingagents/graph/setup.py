# TradingAgents/graph/setup.py

from typing import Any, Callable, Dict
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.agents.utils.agent_states import AgentState

from .analyst_execution import (
    AnalystNodeSpec,
    build_analyst_execution_plan,
    build_analyst_waves,
)
from .conditional_logic import ConditionalLogic


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: Any,
        deep_thinking_llm: Any,
        tool_nodes: Dict[str, ToolNode],
        conditional_logic: ConditionalLogic,
        analyst_concurrency_limit: int = 1,
        max_recur_limit: int = 100,
    ):
        """Initialize with required components."""
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.tool_nodes = tool_nodes
        self.conditional_logic = conditional_logic
        self.analyst_concurrency_limit = analyst_concurrency_limit
        self.max_recur_limit = max_recur_limit

    def _build_analyst_subgraph_node(
        self, spec: AnalystNodeSpec, analyst_node: Callable
    ) -> Callable:
        """Wrap one analyst's agent↔tools loop in an isolated subgraph node.

        Parallel analysts cannot share the parent graph's ``messages``
        channel — each routes on ``messages[-1].tool_calls``, which becomes
        ambiguous when four agents append concurrently. The subgraph gives
        each analyst a private message history; only the analyst's report key
        is written back to the parent state, so concurrent branches never
        write the same channel.
        """
        sub = StateGraph(AgentState)
        sub.add_node(spec.agent_node, analyst_node)
        sub.add_node(spec.tool_node, self.tool_nodes[spec.key])
        sub.add_edge(START, spec.agent_node)
        sub.add_conditional_edges(
            spec.agent_node,
            getattr(self.conditional_logic, f"should_continue_{spec.key}"),
            {spec.tool_node: spec.tool_node, spec.clear_node: END},
        )
        sub.add_edge(spec.tool_node, spec.agent_node)
        compiled = sub.compile()
        recursion_limit = self.max_recur_limit

        def run_analyst_subgraph(state):
            init_state = {
                "messages": [("human", state["company_of_interest"])],
                "company_of_interest": state["company_of_interest"],
                "trade_date": state["trade_date"],
                "asset_type": state.get("asset_type", "stock"),
                "instrument_context": state.get("instrument_context", ""),
                "past_context": state.get("past_context", ""),
                "ticker_brief": state.get("ticker_brief", ""),
                # Reports from earlier waves (if any) — e.g. the sentiment
                # analyst opportunistically cites the market report when it
                # is already available.
                "market_report": state.get("market_report", ""),
                "sentiment_report": state.get("sentiment_report", ""),
                "news_report": state.get("news_report", ""),
                "fundamentals_report": state.get("fundamentals_report", ""),
            }
            result = compiled.invoke(
                init_state, {"recursion_limit": recursion_limit}
            )
            return {spec.report_key: result.get(spec.report_key, "")}

        return run_analyst_subgraph

    def setup_graph(
        self, selected_analysts=["market", "social", "news", "fundamentals"]
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include. Options are:
                - "market": Market analyst
                - "social": Social media analyst
                - "news": News analyst
                - "fundamentals": Fundamentals analyst
        """
        plan = build_analyst_execution_plan(
            selected_analysts,
            concurrency_limit=self.analyst_concurrency_limit,
        )

        analyst_factories = {
            "market": lambda: create_market_analyst(self.quick_thinking_llm),
            "social": lambda: create_sentiment_analyst(self.quick_thinking_llm),
            "news": lambda: create_news_analyst(self.quick_thinking_llm),
            "fundamentals": lambda: create_fundamentals_analyst(self.quick_thinking_llm),
        }

        # Create researcher and manager nodes
        bull_researcher_node = create_bull_researcher(self.quick_thinking_llm)
        bear_researcher_node = create_bear_researcher(self.quick_thinking_llm)
        research_manager_node = create_research_manager(self.deep_thinking_llm)
        trader_node = create_trader(self.quick_thinking_llm)

        # Create risk analysis nodes
        aggressive_analyst = create_aggressive_debator(self.quick_thinking_llm)
        neutral_analyst = create_neutral_debator(self.quick_thinking_llm)
        conservative_analyst = create_conservative_debator(self.quick_thinking_llm)
        portfolio_manager_node = create_portfolio_manager(self.deep_thinking_llm)

        # Create workflow
        workflow = StateGraph(AgentState)

        # Analysts run in parallel (isolated subgraphs) when the concurrency
        # limit allows; otherwise they are chained sequentially as before.
        parallel_analysts = (
            self.analyst_concurrency_limit > 1 and len(plan.specs) > 1
        )

        # Add analyst nodes to the graph
        if parallel_analysts:
            for spec in plan.specs:
                workflow.add_node(
                    spec.agent_node,
                    self._build_analyst_subgraph_node(
                        spec, analyst_factories[spec.key]()
                    ),
                )
        else:
            for spec in plan.specs:
                workflow.add_node(spec.agent_node, analyst_factories[spec.key]())
                workflow.add_node(spec.clear_node, create_msg_delete())
                workflow.add_node(spec.tool_node, self.tool_nodes[spec.key])

        # Add other nodes
        workflow.add_node("Bull Researcher", bull_researcher_node)
        workflow.add_node("Bear Researcher", bear_researcher_node)
        workflow.add_node("Research Manager", research_manager_node)
        workflow.add_node("Trader", trader_node)
        workflow.add_node("Aggressive Analyst", aggressive_analyst)
        workflow.add_node("Neutral Analyst", neutral_analyst)
        workflow.add_node("Conservative Analyst", conservative_analyst)
        workflow.add_node("Portfolio Manager", portfolio_manager_node)

        # Define edges
        if parallel_analysts:
            # Fan analysts out in waves of at most analyst_concurrency_limit:
            # each wave's analysts run concurrently, each subsequent wave (and
            # finally the Bull Researcher) waits for the whole previous wave.
            waves = build_analyst_waves(plan)
            for spec in waves[0]:
                workflow.add_edge(START, spec.agent_node)
            for prev_wave, wave in zip(waves, waves[1:]):
                sources = [s.agent_node for s in prev_wave]
                for spec in wave:
                    workflow.add_edge(sources, spec.agent_node)
            workflow.add_edge(
                [spec.agent_node for spec in waves[-1]], "Bull Researcher"
            )
        else:
            # Start with the first analyst
            workflow.add_edge(START, plan.specs[0].agent_node)

            # Connect analysts in sequence
            for i, spec in enumerate(plan.specs):
                current_analyst = spec.agent_node
                current_tools = spec.tool_node
                current_clear = spec.clear_node

                # Add conditional edges for current analyst
                workflow.add_conditional_edges(
                    current_analyst,
                    getattr(self.conditional_logic, f"should_continue_{spec.key}"),
                    [current_tools, current_clear],
                )
                workflow.add_edge(current_tools, current_analyst)

                # Connect to next analyst or to Bull Researcher if this is the last analyst
                if i < len(plan.specs) - 1:
                    workflow.add_edge(current_clear, plan.specs[i + 1].agent_node)
                else:
                    workflow.add_edge(current_clear, "Bull Researcher")

        # Add remaining edges
        workflow.add_conditional_edges(
            "Bull Researcher",
            self.conditional_logic.should_continue_debate,
            {
                "Bear Researcher": "Bear Researcher",
                "Research Manager": "Research Manager",
            },
        )
        workflow.add_conditional_edges(
            "Bear Researcher",
            self.conditional_logic.should_continue_debate,
            {
                "Bull Researcher": "Bull Researcher",
                "Research Manager": "Research Manager",
            },
        )
        workflow.add_edge("Research Manager", "Trader")
        workflow.add_edge("Trader", "Aggressive Analyst")
        workflow.add_conditional_edges(
            "Aggressive Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Conservative Analyst": "Conservative Analyst",
                "Portfolio Manager": "Portfolio Manager",
            },
        )
        workflow.add_conditional_edges(
            "Conservative Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Neutral Analyst": "Neutral Analyst",
                "Portfolio Manager": "Portfolio Manager",
            },
        )
        workflow.add_conditional_edges(
            "Neutral Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Aggressive Analyst": "Aggressive Analyst",
                "Portfolio Manager": "Portfolio Manager",
            },
        )

        workflow.add_edge("Portfolio Manager", END)

        return workflow
