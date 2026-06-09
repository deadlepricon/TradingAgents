"""Hybrid article ranking: rule-based pre-rank + optional LLM scoring."""

from __future__ import annotations

import hashlib
import logging
import math
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from tradingagents.agents.utils.structured import bind_structured
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.sentiment.calibration import get_applied_reliability_weight
from tradingagents.sentiment.schemas import ArticleScore, ArticleScoreBatch, EventType, StoredArticle
from tradingagents.sentiment.store import SentimentStore

logger = logging.getLogger(__name__)

_TIER1_PUBLISHERS = frozenset(
    {
        "reuters", "bloomberg", "wall street journal", "wsj", "financial times",
        "ft", "cnbc", "marketwatch", "barron's", "barrons", "the economist",
        "associated press", "ap news",
    }
)

_SOURCE_WEIGHTS = {
    "news": 1.0,
    "stocktwits": 0.7,
    "reddit": 0.5,
}


def make_article_id(
    *,
    source: str,
    url: str = "",
    title: str = "",
    published_at: Optional[datetime] = None,
) -> str:
    """Stable dedup key from URL or source+title+date fallback."""
    if url and url.strip():
        key = url.strip().lower()
    else:
        pub = published_at.isoformat() if published_at else ""
        key = f"{source}|{title.strip().lower()}|{pub}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def _ticker_aliases(ticker: str) -> set[str]:
    """Search terms that indicate relevance to the ticker."""
    raw = ticker.upper()
    norm = normalize_symbol(ticker).upper()
    aliases = {raw, norm, raw.replace("-", ""), norm.replace("=X", ""), norm.replace("-", "")}
    # Forex pair legs
    if len(raw) == 6 and raw.isalpha():
        aliases.add(raw[:3])
        aliases.add(raw[3:])
    # Strip Yahoo suffixes for matching
    for suffix in ("=X", "-USD", ".NS", ".BO"):
        if norm.endswith(suffix):
            aliases.add(norm[: -len(suffix)])
    return {a.lower() for a in aliases if a}


def _relevance_bonus(text: str, ticker: str) -> float:
    lower = text.lower()
    aliases = _ticker_aliases(ticker)
    hits = sum(1 for a in aliases if a and a in lower)
    return min(1.0, hits * 0.35)


def _publisher_bonus(publisher: str) -> float:
    if not publisher:
        return 0.0
    lower = publisher.lower()
    return 1.0 if any(p in lower for p in _TIER1_PUBLISHERS) else 0.0


def _recency_score(published_at: Optional[datetime], reference: datetime) -> float:
    if published_at is None:
        return 0.3
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    age_hours = max(0.0, (reference - published_at).total_seconds() / 3600)
    # Half-life ~48 hours
    return math.exp(-age_hours / 48.0)


def _engagement_score(engagement: dict, source: str) -> float:
    if source == "reddit":
        score = engagement.get("score") or 0
        comments = engagement.get("num_comments") or 0
        raw = math.log1p(score) * 0.15 + math.log1p(comments) * 0.1
        return min(1.0, raw)
    if source == "stocktwits":
        tag = (engagement.get("sentiment_tag") or "").lower()
        if tag == "bullish":
            return 0.7
        if tag == "bearish":
            return 0.7
        return 0.4
    return 0.5


def compute_rule_score(article: StoredArticle, reference: Optional[datetime] = None) -> float:
    """Deterministic 0–1 importance pre-rank score."""
    config = get_config()
    weights = config.get("sentiment_rule_weights") or {}
    w_recency = weights.get("recency", 0.35)
    w_source = weights.get("source", 0.25)
    w_engagement = weights.get("engagement", 0.2)
    w_relevance = weights.get("relevance", 0.15)
    w_publisher = weights.get("publisher", 0.05)

    ref = reference or datetime.now(timezone.utc)
    text = f"{article.title} {article.summary}"
    components = {
        "recency": _recency_score(article.published_at, ref),
        "source": _SOURCE_WEIGHTS.get(article.source, 0.5),
        "engagement": _engagement_score(article.engagement, article.source),
        "relevance": _relevance_bonus(text, article.ticker),
        "publisher": _publisher_bonus(article.publisher)
        * get_applied_reliability_weight(
            article.source,
            article.publisher or "unknown",
        ),
    }
    score = (
        w_recency * components["recency"]
        + w_source * components["source"]
        + w_engagement * components["engagement"]
        + w_relevance * components["relevance"]
        + w_publisher * components["publisher"]
    )
    total_w = w_recency + w_source + w_engagement + w_relevance + w_publisher
    return round(min(1.0, max(0.0, score / total_w)), 4)


def apply_rule_scores(articles: list[StoredArticle], reference: Optional[datetime] = None) -> list[StoredArticle]:
    for article in articles:
        article.rule_score = compute_rule_score(article, reference)
    articles.sort(key=lambda a: a.rule_score, reverse=True)
    return articles


def _render_batch_prompt(ticker: str, articles: list[StoredArticle]) -> list:
    lines = []
    for a in articles:
        pub = a.published_at.strftime("%Y-%m-%d") if a.published_at else "unknown"
        lines.append(
            f"- id={a.id} | source={a.source} | published={pub}\n"
            f"  title: {a.title}\n"
            f"  summary: {(a.summary or '')[:300]}"
        )
    body = "\n".join(lines)
    system = (
        f"You score financial news and social posts for importance and relevance to {ticker}. "
        "Return a score entry for every article id listed. "
        "importance_score: how market-moving or noteworthy (1=trivial, 10=major catalyst). "
        "relevance_score: how directly related to the ticker (1=tangential, 10=core). "
        "event_type: classify each article as one of earnings (results/guidance), macro "
        "(Fed/rates/GDP), regulatory (SEC/law), product (launch/deal), rumor (unverified), "
        "opinion (retail take), or other."
    )
    human = f"Score these articles for {ticker}:\n\n{body}"
    return [SystemMessage(content=system), HumanMessage(content=human)]


def score_articles_with_llm(
    llm: Any,
    ticker: str,
    articles: list[StoredArticle],
    *,
    batch_size: int = 8,
    store: Optional[SentimentStore] = None,
) -> list[StoredArticle]:
    """LLM-score top articles; skip those already scored unless content changed."""
    if not llm or not articles:
        return articles

    store = store or SentimentStore()
    structured_llm = bind_structured(llm, ArticleScoreBatch, "Sentiment Article Scorer")
    to_score = []
    for article in articles:
        existing = store.get_article(article.id)
        if existing and existing.importance_score is not None:
            article.importance_score = existing.importance_score
            article.relevance_score = existing.relevance_score
            article.score_rationale = existing.score_rationale
            article.event_type = existing.event_type
        else:
            to_score.append(article)

    for i in range(0, len(to_score), batch_size):
        batch = to_score[i : i + batch_size]
        messages = _render_batch_prompt(ticker, batch)
        try:
            if structured_llm is not None:
                result = structured_llm.invoke(messages)
                scores = result.scores
            else:
                response = llm.invoke(messages)
                # Free-text fallback: no structured parse; skip scoring this batch
                logger.warning("Sentiment scorer: no structured output; skipping batch")
                continue
        except Exception as exc:
            logger.warning("Sentiment LLM scoring failed: %s", exc)
            continue

        score_map = {s.article_id: s for s in scores}
        for article in batch:
            scored = score_map.get(article.id)
            if not scored:
                continue
            article.importance_score = scored.importance_score
            article.relevance_score = scored.relevance_score
            article.score_rationale = scored.one_line_rationale
            article.event_type = scored.event_type
            store.update_article_metadata(
                article.id,
                importance_score=scored.importance_score,
                relevance_score=scored.relevance_score,
                score_rationale=scored.one_line_rationale,
                event_type=scored.event_type,
            )

    articles.sort(
        key=lambda a: (a.importance_score or 0) * 0.6 + a.rule_score * 10 * 0.4,
        reverse=True,
    )
    return articles


def format_ranked_articles_block(articles: list[StoredArticle]) -> str:
    """Render stored ranked articles for the sentiment analyst prompt."""
    if not articles:
        return "<no ranked articles in store for this ticker>"
    lines = [f"## Ranked articles ({len(articles)} items, importance-weighted)"]
    for i, a in enumerate(articles, 1):
        imp = f"{a.importance_score:.1f}" if a.importance_score else "—"
        rel = f"{a.relevance_score:.1f}" if a.relevance_score else "—"
        pub = a.published_at.strftime("%Y-%m-%d") if a.published_at else "?"
        event = a.event_type.value if a.event_type else "—"
        lines.append(
            f"### {i}. [{a.source}] {a.title} (importance={imp}, relevance={rel}, "
            f"event={event}, rule={a.rule_score:.2f})"
        )
        lines.append(f"Publisher: {a.publisher or 'n/a'} · Published: {pub}")
        if a.summary:
            lines.append(a.summary[:400])
        if a.url:
            lines.append(f"Link: {a.url}")
        if a.score_rationale:
            lines.append(f"Rationale: {a.score_rationale}")
        lines.append("")
    return "\n".join(lines)
