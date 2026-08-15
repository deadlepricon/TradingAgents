from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    get_analyst_preamble,
    get_analyst_scope_adjective,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
    get_report_style_instruction,
)
from tradingagents.dataflows.config import get_config

# Returned instead of running the agent when the instrument has no company
# behind it. Written as a report rather than an empty string so downstream
# prompts render a clear "not applicable" instead of a blank section that
# reads like a data-fetch failure.
_CRYPTO_SKIP_REPORT = (
    "Not applicable: this instrument is a crypto asset, not a company. "
    "Balance sheet, cash flow, income statement, and company-profile data do "
    "not exist for it, so no fundamentals analysis was performed. Weigh the "
    "market, sentiment, and news reports accordingly."
)


def create_fundamentals_analyst(llm):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = get_instrument_context_from_state(state)

        # Crypto has no financial statements. Running the agent anyway burned
        # a full tool-call budget per cycle to produce prose that then
        # propagated into every downstream prompt as if it were real company
        # analysis. Short-circuit before any LLM call.
        if state.get("asset_type") == "crypto":
            return {
                "messages": [AIMessage(content=_CRYPTO_SKIP_REPORT)],
                "fundamentals_report": _CRYPTO_SKIP_REPORT,
            }

        tools = [
            get_fundamentals,
            get_balance_sheet,
            get_cashflow,
            get_income_statement,
        ]

        scope = get_analyst_scope_adjective()
        detail = (
            "Focus on the metrics and trends that matter most for a trading view."
            if scope == "concise"
            else "Make sure to include as much detail as possible."
        )
        system_message = (
            f"You are a researcher tasked with analyzing fundamental information over the past week about a company. Please write a {scope} report of the company's fundamental information such as financial documents, company profile, basic company financials, and company financial history to gain a full view of the company's fundamental information to inform traders. {detail} Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
            + " Use the available tools: `get_fundamentals` for comprehensive company analysis, `get_balance_sheet`, `get_cashflow`, and `get_income_statement` for specific financial statements."
            + get_report_style_instruction(include_table=True)
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "{preamble}"
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. {instrument_context}{ticker_brief}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        max_tool_rounds = get_config().get("max_tool_rounds")
        rounds_used = sum(
            1
            for m in state["messages"]
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
        )
        budget_exhausted = (
            max_tool_rounds is not None and rounds_used >= int(max_tool_rounds)
        )
        if budget_exhausted:
            system_message += (
                "\n\nTOOL BUDGET EXHAUSTED: you may NOT call any more tools."
                " Write your final report now using only the data already"
                " gathered above."
            )

        prompt = prompt.partial(preamble=get_analyst_preamble())
        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)
        prompt = prompt.partial(ticker_brief=get_ticker_brief_from_state(state))

        chain = prompt | (llm if budget_exhausted else llm.bind_tools(tools))

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
