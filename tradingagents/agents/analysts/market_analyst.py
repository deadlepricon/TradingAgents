from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    get_instrument_context_from_state,
    get_indicators,
    get_report_style_instruction,
    get_stock_data,
    get_verified_market_snapshot,
)
from tradingagents.dataflows.config import get_config


def create_market_analyst(llm):

    def market_analyst_node(state):
        current_date = state["trade_date"]
        instrument_context = get_instrument_context_from_state(state)

        tools = [
            get_stock_data,
            get_indicators,
            get_verified_market_snapshot,
        ]

        system_message = (
            """You are a **day-trading** market analyst. Your job is tactical: characterize today's
session regime, identify intraday/swing entry zones, and size risk — not multi-year macro calls.
Select up to **8 indicators** from the list below that give complementary, non-redundant insight
for short-horizon decisions. Prefer fast signals (10 EMA, 20 SMA, RSI, CCI, ATR, ADX, MFI,
Bollinger) over slow structural ones unless the asset is in a strong multi-week trend.

**Day-trading playbook:**
1. Call `adx` first (or early) — ADX > 25 = trend day (trust breakouts/MACD); ADX < 20 = range day (fade band extremes).
2. Use `atr` for stop distance and position sizing on every report.
3. Before fading RSI/CCI extremes, confirm ADX — strong trends stay extreme.
4. Use `mfi` or `vwma` to confirm moves with volume/money flow.
5. Treat `close_200_sma` as background context only — not a primary day-trade trigger.

Moving Averages:
- close_10_ema: 10 EMA — fastest trend line; intraday bias and pullback entries.
- close_20_sma: 20 SMA — short swing anchor (~1 month on daily bars); session trend filter.
- close_50_sma: 50 SMA — medium-term dynamic support/resistance.
- close_200_sma: 200 SMA — macro backdrop only; slow, not for timing day entries.

MACD Related:
- macd: MACD line — momentum crossovers and divergence.
- macds: MACD Signal — crossover trigger with MACD line.
- macdh: MACD Histogram — momentum acceleration/deceleration.

Momentum / Regime:
- rsi: RSI — overbought/oversold (70/30); check ADX before counter-trend fades.
- cci: CCI — fast oscillator; ±100 extremes on volatile assets (crypto, high ATR).
- adx: ADX — trend STRENGTH filter (not direction); essential day-trading regime read.

Volatility:
- boll / boll_ub / boll_lb: Bollinger Bands — range extremes and breakout rides.
- atr: ATR — volatility for stops and size; always include for day trading.

Volume / Flow:
- vwma: VWMA — volume-weighted trend confirmation.
- mfi: MFI — volume-weighted RSI; > 80 overbought / < 20 oversold with flow confirmation.

Rules:
- Avoid redundant picks (e.g. do not select both rsi and stochrsi).
- Use exact indicator names in tool calls or they will fail.
- Call `get_stock_data` first, then `get_indicators` once per indicator.
- End with `get_verified_market_snapshot` — it is the source of truth for exact OHLCV and indicator values.
- Flag any conflict between tools and the verified snapshot.
- Do not invent support/resistance bounces or % moves without tool-backed dates and prices.
- Conclude with actionable day-trade context: regime (trend vs range), key levels, and ATR-based risk."""
            + get_report_style_instruction(include_table=True)
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        # Tool-round budget: once exhausted, force a final report from the
        # data gathered so far instead of letting the indicator loop spiral
        # into many sequential LLM+data round trips.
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

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        chain = prompt | (llm if budget_exhausted else llm.bind_tools(tools))

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "market_report": report,
        }

    return market_analyst_node
