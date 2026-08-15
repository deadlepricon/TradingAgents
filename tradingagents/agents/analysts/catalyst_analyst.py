"""Catalyst Analyst — what is happening to this instrument, and does it matter.

Merges the News and Fundamentals analysts. They were two agents answering one
question ("what has changed about this instrument's situation?") with
different tools, and each independently spent a tool-call budget producing
prose that the same downstream agents then read side by side.

Branches on ``asset_type``:

* **Equities** get the full treatment — company news, macro backdrop, insider
  transactions, and the financial statements.
* **Crypto** gets news and macro only. Financial-statement tools return
  nothing meaningful for a coin, and the previous Fundamentals agent burned a
  tool budget per cycle generating company analysis for instruments that have
  no company, which then propagated downstream as if it were real. The crypto
  branch is deliberately thin: this desk has no on-chain, ETF-flow, or
  funding-rate data source yet, and the prompt says so rather than inviting
  the model to improvise one.
"""

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.utils.agent_utils import (
    get_analyst_preamble,
    get_analyst_scope_adjective,
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_global_news,
    get_income_statement,
    get_insider_transactions,
    get_instrument_context_from_state,
    get_news,
    get_report_style_instruction,
    get_ticker_brief_from_state,
)
from tradingagents.dataflows.config import get_config

_EQUITY_BRIEF = """You are a catalyst analyst covering **{ticker}**. Your question is: what has
changed in this instrument's situation, and does any of it matter over a 3-10 trading day hold?

Cover both halves of the picture and weigh them against that horizon:

**1. Events and news.** Use `get_news` for instrument-specific coverage and `get_global_news` for
the macro backdrop. Use `get_insider_transactions` when insider buying or selling would change the
read. Prioritise *dated, scheduled, or already-occurred* events over commentary — an earnings date,
a guidance change, a regulatory ruling, a supply agreement. Vague sentiment is the sentiment
analyst's job, not yours.

**2. Fundamental condition.** Use `get_fundamentals` for the overall picture and
`get_balance_sheet`, `get_cashflow`, `get_income_statement` when a specific claim needs checking.
At a swing horizon fundamentals rarely trigger the trade — they tell you whether the instrument can
absorb a shock and whether a move has something real underneath it. Report the condition, not a
valuation essay.

Then state explicitly:
- Which catalysts land **inside** the next 3-10 trading days, with dates where known.
- Which are longer-dated and therefore background for this trade.
- Whether the fundamental condition supports, contradicts, or is neutral toward recent price action.

If a tool returns nothing usable, say so. A thin catalyst picture is a real and useful finding."""

_CRYPTO_BRIEF = """You are a catalyst analyst covering **{ticker}**, a crypto asset. Your question
is: what has changed in this asset's situation, and does any of it matter over a 3-10 trading day
hold?

Use `get_news` for asset-specific coverage and `get_global_news` for the macro backdrop that drives
crypto — rates, liquidity, dollar strength, regulatory action, and large-cap crypto correlation.

This asset has no financial statements, no earnings, and no insiders. Do not analyse it as a
company and do not substitute equity-style fundamentals.

Be explicit about a limitation: this desk currently has **no on-chain data, no ETF-flow data, and
no funding-rate or open-interest feed**. Those are the fundamentals that would matter most here and
you do not have them. Work from news and macro, and state plainly that the fundamental picture is
incomplete rather than inferring on-chain conditions you cannot see.

Then state explicitly:
- Which catalysts land **inside** the next 3-10 trading days, with dates where known.
- Which are longer-dated and therefore background for this trade.
- What the macro backdrop implies for risk appetite over that window."""


def create_catalyst_analyst(llm):
    def catalyst_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]
        asset_type = state.get("asset_type", "stock")
        instrument_context = get_instrument_context_from_state(state)
        is_crypto = asset_type == "crypto"

        tools = [get_news, get_global_news]
        if not is_crypto:
            tools += [
                get_insider_transactions,
                get_fundamentals,
                get_balance_sheet,
                get_cashflow,
                get_income_statement,
            ]

        scope = get_analyst_scope_adjective()
        brief = (_CRYPTO_BRIEF if is_crypto else _EQUITY_BRIEF).format(ticker=ticker)
        system_message = (
            brief
            + f"\n\nWrite a {scope} report."
            + get_report_style_instruction(include_table=True)
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "{preamble}"
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. "
                    "{instrument_context}{ticker_brief}",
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

        report = "" if result.tool_calls else result.content

        return {
            "messages": [result],
            "catalyst_report": report,
        }

    return catalyst_analyst_node
