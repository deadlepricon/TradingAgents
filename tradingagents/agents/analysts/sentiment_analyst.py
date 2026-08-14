"""Sentiment analyst — multi-source sentiment analysis for a target ticker.

Previously named ``social_media_analyst``. Renamed and redesigned because
the old version had a prompt that demanded social-media analysis but the
only tool available was Yahoo Finance news — which led LLMs to fabricate
Reddit/X/StockTwits content under prompt pressure (verified live).

The redesigned agent pre-fetches three complementary data sources before
the LLM is invoked and injects them into the prompt as structured blocks:

  1. News headlines     — Yahoo Finance (institutional framing)
  2. StockTwits messages — retail-trader posts indexed by cashtag, with
                           user-labeled Bullish/Bearish sentiment tags
  3. Reddit posts        — r/wallstreetbets, r/stocks, r/investing

The agent does not use tool-calling; the data is in the prompt from
turn 0. Output uses the structured-output pattern (json_schema for
OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic), falling
back to free-text generation for providers that lack native support, so
the sentiment header (band + score + confidence) is deterministic across
runs and providers instead of free-form per-model prose.

See: https://github.com/TauricResearch/TradingAgents/issues/557
See: https://github.com/TauricResearch/TradingAgents/issues/796
"""

from datetime import datetime, timedelta

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.schemas import SentimentReport, render_sentiment_report
from tradingagents.agents.utils.agent_utils import (
    get_instrument_context_from_state,
    get_language_instruction,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)
from tradingagents.sentiment.pipeline import run_sentiment_pipeline


def _seven_days_back(trade_date: str) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")


def create_sentiment_analyst(llm):
    """Create a sentiment analyst node for the trading graph.

    Pre-fetches news + StockTwits + Reddit data, injects them into the
    prompt as structured blocks, and produces a deterministic sentiment
    report via structured output (with a free-text fallback for providers
    that do not support it).
    """
    structured_llm = bind_structured(llm, SentimentReport, "Sentiment Analyst")

    def sentiment_analyst_node(state):
        ticker = state["company_of_interest"]
        end_date = state["trade_date"]
        start_date = _seven_days_back(end_date)
        instrument_context = get_instrument_context_from_state(state)

        # Hierarchical sentiment book (hour→day→week→month) + live social pulse.
        # Pipeline fetches StockTwits/Reddit once and returns prompt blocks.
        pipeline = run_sentiment_pipeline(ticker, end_date, llm)
        hierarchy_block = pipeline.get("hierarchy_block") or pipeline.get("horizon_block", "")
        ranked_articles_block = pipeline.get("ranked_articles_block", "")
        signals_block = pipeline.get("signals_block", "")
        divergence_block = pipeline.get("divergence_block", "")
        stocktwits_block = pipeline.get("stocktwits_block", "")
        reddit_block = pipeline.get("reddit_block", "")
        market_snippet = (state.get("market_report") or "")[:600]

        system_message = _build_system_message(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            hierarchy_block=hierarchy_block,
            ranked_articles_block=ranked_articles_block,
            signals_block=signals_block,
            divergence_block=divergence_block,
            stocktwits_block=stocktwits_block,
            reddit_block=reddit_block,
            market_snippet=market_snippet,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    "\n{system_message}\n"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(current_date=end_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        # Format the template into a concrete message list so the structured
        # and free-text paths receive the same input. No bind_tools — the
        # data is already in the prompt.
        formatted_messages = prompt.format_messages(messages=state["messages"])

        report_text = invoke_structured_or_freetext(
            structured_llm,
            llm,
            formatted_messages,
            render_sentiment_report,
            "Sentiment Analyst",
        )

        return {
            "messages": [AIMessage(content=report_text)],
            "sentiment_report": report_text,
        }

    return sentiment_analyst_node


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    hierarchy_block: str,
    ranked_articles_block: str,
    signals_block: str,
    divergence_block: str,
    stocktwits_block: str,
    reddit_block: str,
    market_snippet: str = "",
) -> str:
    """Assemble the sentiment-analyst system message with structured data blocks."""
    market_section = ""
    if market_snippet.strip():
        market_section = f"""
### Market analyst excerpt (qualitative backup)
<start_of_market_excerpt>
{market_snippet}
<end_of_market_excerpt>
"""
    return f"""You are a financial market sentiment analyst. Your task is to produce a comprehensive sentiment report for {ticker} covering the period from {start_date} to {end_date}, drawing on the hierarchical sentiment book (hour → day → week → month), contrarian signals, sentiment–price divergence, and live social data collected for you.

## Data sources (pre-fetched, in this prompt)

### Hierarchical sentiment book — primary historical context
This is the durable sentiment memory for {ticker}. Hours roll into days, days into month-weeks (W1–W5), weeks into months. Prefer higher levels for regime; use recent hours for the pulse.

<start_of_hierarchy>
{hierarchy_block}
<end_of_hierarchy>

### Current-cycle headlines (ephemeral — not stored long-term)
Top items from this fetch only; use as supporting detail under the hierarchy.

<start_of_ranked_articles>
{ranked_articles_block}
<end_of_ranked_articles>

### Contrarian / retail extreme signals
<start_of_signals>
{signals_block}
<end_of_signals>

### Sentiment–price divergence
<start_of_divergence>
{divergence_block}
<end_of_divergence>
{market_section}
### StockTwits messages — live retail-trader pulse (past ~30 messages)
Fast-moving signal. Each message carries a user-labeled sentiment tag (Bullish / Bearish / no-label) plus the message body.

<start_of_stocktwits>
{stocktwits_block}
<end_of_stocktwits>

### Reddit posts — live community discussion (past 7 days)
Community discussion. Engagement signal via upvote score and comment count. Subreddit character matters (r/wallstreetbets is often contrarian/exuberant; r/stocks more measured; r/investing longer-term).

<start_of_reddit>
{reddit_block}
<end_of_reddit>

## How to analyze this data (best practices)

1. **Start with the hierarchy.** Compare recent hours → today → current week slot → month. A bullish hour against a bearish month is a different signal than aligned bullishness across all levels.

2. **Treat week/month summaries as regime.** Day and hour buckets are noisier; use them for timing and catalysts, not for the base bias.

3. **Weight current-cycle headlines as supporting evidence only.** They refresh every run and are not the durable memory — the hierarchy is.

4. **Read the StockTwits Bullish/Bearish ratio as a leading retail-sentiment signal.** A 70/30 bullish/bearish split is moderately bullish; ≥90/10 may indicate over-extension and contrarian risk; 50/50 is uncertainty. Sample size matters — base rates on the actual message count, not percentages alone.

5. **Look for cross-source divergences.** If the hierarchy is bearish but live StockTwits is overwhelmingly bullish, that mismatch is itself a signal.

6. **Weight Reddit posts by engagement.** A 400-upvote / 200-comment thread reflects community attention; a 3-upvote post is noise.

7. **Distinguish opinion from event.** News headlines are events; StockTwits posts are often opinion. Prefer catalysts in your final read.

8. **Contrarian extremes are contrarian risk, not auto-direction.** When retail_extreme_bullish or retail_extreme_bearish flags appear, note crowded positioning — do not automatically fade or follow.

9. **Use divergence context.** Bullish sentiment with falling price warrants caution; bearish sentiment with rising price may indicate a squeeze. Include a "Horizon + divergence context" paragraph citing week/month trends and the divergence label.

10. **Identify recurring narrative themes** from the hierarchy theme lists. What keeps showing up across days and weeks?

11. **Be honest about data limits.** If StockTwits returned only a handful of messages, or hierarchy buckets are sparse, flag this in `confidence` and the narrative.

12. **Past sentiment is not predictive.** Frame conclusions as signal for the trader to weigh alongside fundamentals and technicals, not as a price call.

## Output fields

Fill the following fields:

- **overall_band**: Exactly one of Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. Use Mixed when sources point in clearly different directions; Neutral only when all sources are genuinely silent.
- **overall_score**: A number from 0 (maximally bearish) to 10 (maximally bullish); 5 is neutral. Keep it consistent with overall_band.
- **confidence**: low / medium / high, based on data quality and sample size.
- **narrative**: Full source-by-source breakdown, divergences, dominant narrative themes, catalysts and risks, and a markdown summary table of key sentiment signals (direction, source, supporting evidence).

{get_language_instruction()}"""


# ---------------------------------------------------------------------------
# Backwards-compatibility shim
# ---------------------------------------------------------------------------
def create_social_media_analyst(llm):
    """Deprecated alias for :func:`create_sentiment_analyst`.

    Kept so existing code that imports ``create_social_media_analyst``
    continues to work.

    .. deprecated::
        Import :func:`create_sentiment_analyst` directly instead.
    """
    import warnings
    warnings.warn(
        "create_social_media_analyst is deprecated and will be removed in a "
        "future version. Use create_sentiment_analyst instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return create_sentiment_analyst(llm)
