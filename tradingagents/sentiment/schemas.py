"""Models for the hierarchical sentiment store (hour → day → week → month)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tradingagents.agents.schemas import SentimentBand


class EventType(str, Enum):
    EARNINGS = "earnings"
    MACRO = "macro"
    REGULATORY = "regulatory"
    PRODUCT = "product"
    RUMOR = "rumor"
    OPINION = "opinion"
    OTHER = "other"


class StoredArticle(BaseModel):
    """In-memory article/post used while building the current hour summary.

    Not persisted long-term — only hierarchical summaries are saved.
    """

    id: str
    ticker: str
    source: Literal["news", "stocktwits", "reddit"]
    title: str
    summary: str = ""
    url: str = ""
    publisher: str = ""
    published_at: Optional[datetime] = None
    ingested_at: datetime
    engagement: dict = Field(default_factory=dict)
    rule_score: float = 0.0
    importance_score: Optional[float] = None
    relevance_score: Optional[float] = None
    article_sentiment: Optional[float] = None
    score_rationale: Optional[str] = None
    event_type: Optional[EventType] = None


class ArticleScore(BaseModel):
    """LLM importance/relevance score for a single article."""

    article_id: str
    importance_score: float = Field(ge=1.0, le=10.0)
    relevance_score: float = Field(ge=1.0, le=10.0)
    event_type: EventType = EventType.OTHER
    # Optional directional score 0–10 (5 = neutral). When omitted, heuristics apply.
    sentiment_score: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    one_line_rationale: str = ""


class ArticleScoreBatch(BaseModel):
    """Batch of LLM scores returned in one structured call."""

    scores: list[ArticleScore]


PeriodLevel = Literal["hour", "day", "week", "month"]


class PeriodSummary(BaseModel):
    """Compact sentiment summary for one time bucket."""

    level: PeriodLevel
    key: str
    score: float = 5.0
    band: SentimentBand = SentimentBand.NEUTRAL
    confidence: Literal["low", "medium", "high"] = "low"
    summary: str = ""
    themes: list[str] = Field(default_factory=list)
    headlines: list[str] = Field(default_factory=list)
    source_mix: dict[str, int] = Field(default_factory=dict)
    item_count: int = 0
    trend_vs_prior: Optional[float] = None
    updated_at: datetime = Field(default_factory=lambda: datetime.utcnow())


class HorizonSentiment(BaseModel):
    """Compatibility view of a period summary for divergence / outcomes."""

    ticker: str
    horizon: Literal["daily", "weekly", "monthly", "quarterly", "hourly"]
    period_end_date: str
    overall_score: float
    overall_band: SentimentBand
    confidence: Literal["low", "medium", "high"]
    article_count: int
    source_diversity: int
    trend_vs_prior: Optional[float] = None
    top_article_ids: list[str] = Field(default_factory=list)
    computed_at: datetime
    summary: str = ""


@dataclass
class ContrarianSignals:
    ticker: str
    trade_date: str
    stocktwits_bull_pct: Optional[int]
    stocktwits_bear_pct: Optional[int]
    stocktwits_sample_size: int
    retail_extreme_bullish: bool
    retail_extreme_bearish: bool
    reddit_attention_spike: bool
    reddit_top_score: Optional[int]


@dataclass
class DivergenceContext:
    ticker: str
    trade_date: str
    weekly_score: float
    return_5d_pct: Optional[float]
    price_vs_sma50: Literal["above", "below", "at", "unknown"]
    divergence_label: Literal[
        "aligned_bullish",
        "aligned_bearish",
        "bullish_sentiment_bearish_price",
        "bearish_sentiment_bullish_price",
        "mixed",
        "insufficient_data",
    ]


@dataclass
class SentimentContextRow:
    ticker: str
    trade_date: str
    weekly_score: Optional[float]
    daily_score: Optional[float]
    return_5d_pct: Optional[float]
    price_vs_sma50: Optional[str]
    divergence_label: Optional[str]
    retail_extreme_bullish: bool
    retail_extreme_bearish: bool
    computed_at: datetime


@dataclass
class SentimentOutcomeRow:
    ticker: str
    trade_date: str
    weekly_score: Optional[float]
    daily_score: Optional[float]
    divergence_label: Optional[str]
    retail_extreme_bullish: bool
    price_at_signal: Optional[float]
    forward_return_1d: Optional[float]
    forward_return_5d: Optional[float]
    recorded_at: datetime


@dataclass
class SourceCalibrationRow:
    source: str
    publisher: str
    asset_type: str
    reliability_weight: float
    sample_count: int
    avg_signed_return: Optional[float]
    updated_at: datetime


@dataclass
class TickerSentimentBook:
    """One mutable hierarchy file per ticker."""

    ticker: str
    hours: dict[str, PeriodSummary] = field(default_factory=dict)
    days: dict[str, PeriodSummary] = field(default_factory=dict)
    weeks: dict[str, PeriodSummary] = field(default_factory=dict)
    months: dict[str, PeriodSummary] = field(default_factory=dict)
    last_context: Optional[SentimentContextRow] = None
    outcomes: list[SentimentOutcomeRow] = field(default_factory=list)
