from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tradingagents.agents.utils.agent_utils import (
    get_analyst_preamble,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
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
            """You are a **swing-trading** market analyst. The desk holds positions for roughly
**3 to 10 trading days**. Your job is to characterize multi-day structure on daily bars: the
prevailing trend, where the swing highs and lows sit, how much room there is to the next level,
and how much volatility a stop has to absorb over that horizon.

This is not intraday scalping and it is not a multi-year macro call. A setup that resolves inside
one session is too fast to be actionable here; a thesis that needs two quarters to play out is too
slow. Judge everything against the 3-10 day window.

Select up to **8 indicators** below that give complementary, non-redundant insight. Favour the
20/50 SMA structure, ADX, ATR, MACD, and Bollinger over the fastest oscillators — a 10 EMA cross
is mostly noise at this holding period.

**Swing playbook:**
1. Establish trend first: price against the 20 and 50 SMA, confirmed by `adx`.
   ADX > 25 = trend worth holding through pullbacks; ADX < 20 = range, trade the edges.
2. Use `atr` for stop distance. At a multi-day hold a stop inside one ATR of entry is noise-bait;
   roughly 2x ATR is the working default. Always report the ATR figure explicitly.
3. Identify the nearest swing high and swing low. Reward-to-risk over the next 3-10 days is the
   distance to that level divided by the ATR-based stop — state it.
4. Before fading an RSI/CCI extreme, confirm with ADX: strong trends stay extreme for days.
5. Use `mfi` or `vwma` to confirm a move has real participation behind it.
6. `close_200_sma` is backdrop: it tells you whether a swing long is with or against the primary
   trend. It is not an entry trigger.

Moving Averages:
- close_10_ema: 10 EMA — fast; pullback entries within an established trend only.
- close_20_sma: 20 SMA — the primary swing anchor on daily bars.
- close_50_sma: 50 SMA — medium-term dynamic support/resistance; swing trend filter.
- close_200_sma: 200 SMA — primary-trend backdrop.

MACD Related:
- macd: MACD line — momentum crossovers and divergence; well matched to a multi-day hold.
- macds: MACD Signal — crossover trigger with MACD line.
- macdh: MACD Histogram — momentum acceleration/deceleration.

Momentum / Regime:
- rsi: RSI — overbought/oversold (70/30); check ADX before counter-trend fades.
- cci: CCI — fast oscillator; ±100 extremes on volatile assets (crypto, high ATR).
- adx: ADX — trend STRENGTH (not direction); decides whether to hold through pullbacks.

Volatility:
- boll / boll_ub / boll_lb: Bollinger Bands — range extremes and squeeze/expansion setups.
- atr: ATR — volatility for stops and sizing; always include it.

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
- Conclude with: regime (trend vs range), the nearest swing high and low as concrete prices, the
  ATR figure, and the resulting reward-to-risk over a 3-10 day hold."""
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
            "market_report": report,
        }

    return market_analyst_node
