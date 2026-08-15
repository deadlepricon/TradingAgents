from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    get_analyst_preamble,
    get_analyst_scope_adjective,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_global_news,
    get_insider_transactions,
    get_news,
    get_report_style_instruction,
)
from tradingagents.dataflows.config import get_config


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        asset_label = "company" if asset_type == "stock" else "asset"
        instrument_context = get_instrument_context_from_state(state)

        # ``get_insider_transactions`` is registered on the news ToolNode but
        # was missing from this bind_tools list, so the model could never call
        # it and the data was unreachable from anywhere in the graph. Insider
        # buying/selling is only meaningful for equities, so it is offered for
        # stocks and withheld for crypto.
        tools = [
            get_news,
            get_global_news,
        ]
        if asset_type == "stock":
            tools.append(get_insider_transactions)

        scope = get_analyst_scope_adjective()
        insider_hint = (
            " Use `get_insider_transactions(ticker)` when insider buying or"
            " selling would materially change the read on the company."
            if asset_type == "stock"
            else ""
        )
        system_message = (
            f"You are a news researcher tasked with analyzing recent news and trends over the past week. Please write a {scope} report of the current state of the world that is relevant for trading and macroeconomics. Use the available tools: get_news(query, start_date, end_date) for {asset_label}-specific or targeted news searches, and get_global_news(curr_date, look_back_days, limit) for broader macroeconomic news.{insider_hint} Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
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
            "news_report": report,
        }

    return news_analyst_node
