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
from tradingagents.dataflows.reddit import fetch_reddit_posts
from tradingagents.dataflows.stocktwits import fetch_stocktwits_messages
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

        # Run persistent ingest → rank → rollup pipeline (stores articles in
        # SQLite and builds multi-horizon context). Live social fetch below
        # captures the fast-moving pulse the store may lag.
        pipeline = run_sentiment_pipeline(ticker, end_date, llm)
        ranked_articles_block = pipeline["ranked_articles_block"]
        horizon_block = pipeline["horizon_block"]
        signals_block = pipeline.get("signals_block", "")
        divergence_block = pipeline.get("divergence_block", "")
        market_snippet = (state.get("market_report") or "")[:600]

        stocktwits_block = fetch_stocktwits_messages(ticker, limit=30)
        reddit_block = fetch_reddit_posts(ticker)

        system_message = _build_system_message(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            ranked_articles_block=ranked_articles_block,
            horizon_block=horizon_block,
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
    ranked_articles_block: str,
    horizon_block: str,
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
    return f"""You are a financial market sentiment analyst. Your task is to produce a comprehensive sentiment report for {ticker} covering the period from {start_date} to {end_date}, drawing on ranked stored articles, multi-horizon sentiment context, contrarian signals, sentiment–price divergence, and live social data collected for you.

## Data sources (pre-fetched, in this prompt)

### Ranked articles — importance-weighted store (news + social history)
Articles are pre-ranked by rule-based signals and LLM importance scores. Weight higher-importance items more heavily in your conclusions. Event-typed catalysts outweigh opinion posts.

<start_of_ranked_articles>
{ranked_articles_block}
<end_of_ranked_articles>

### Multi-horizon sentiment — daily / weekly / monthly / quarterly rollups
Longer horizons reveal regime and narrative shifts beyond the 7-day window.

<start_of_horizons>
{horizon_block}
<end_of_horizons>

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

1. **Start with the multi-horizon block.** Compare daily vs weekly vs monthly vs quarterly scores. A bullish daily read against a bearish quarterly backdrop is a different signal than aligned bullishness across all horizons.

2. **Weight ranked articles by importance and relevance scores.** High-importance news events outweigh low-relevance social noise. Cite specific ranked articles as evidence.

3. **Read the StockTwits Bullish/Bearish ratio as a leading retail-sentiment signal.** A 70/30 bullish/bearish split is moderately bullish; ≥90/10 may indicate over-extension and contrarian risk; 50/50 is uncertainty. Sample size matters — base rates on the actual message count, not percentages alone.

4. **Look for cross-source divergences.** If stored news framing is bearish but live StockTwits is overwhelmingly bullish, that mismatch is itself a signal — it can mean retail is leaning into a thesis the news flow hasn't caught up to (or vice versa, that retail is chasing while institutions are cautious).

5. **Weight Reddit posts by engagement.** A 400-upvote / 200-comment thread reflects community attention; a 3-upvote post is noise. Read the body excerpts for context — the title alone often misleads.

6. **Distinguish opinion from event.** A news headline ("Nvidia announces $500M Corning deal") is an event; a StockTwits post ("buying NVDA, this is going to moon") is opinion. Both are inputs but should be weighted differently in your conclusions. Prefer event-typed articles over opinion in your final read.

7. **Contrarian extremes are contrarian risk, not auto-direction.** When retail_extreme_bullish or retail_extreme_bearish flags appear, note crowded positioning — do not automatically fade or follow.

8. **Use divergence context.** Bullish sentiment with falling price warrants caution; bearish sentiment with rising price may indicate a squeeze. Include a "Horizon + divergence context" paragraph citing weekly/monthly trends and the divergence label.

9. **Identify recurring narrative themes.** What topic keeps coming up across sources and horizons? That's the dominant narrative driving current sentiment.

10. **Be honest about data limits.** If StockTwits returned only a handful of messages, or one or more sources returned an "<unavailable>" placeholder, the sentiment read is less robust — flag this explicitly in the `confidence` field and the narrative. If the sources are silent on a given subreddit, say so.

11. **Identify catalysts and risks** that emerge across sources — news of upcoming earnings, product launches, competitive threats, macro headlines, etc.

12. **Past sentiment is not predictive.** Frame your conclusions as signal for the trader to weigh alongside fundamentals and technicals, not as a price call. Include a brief "Horizon context" paragraph in the narrative citing W/M/Q trends.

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
