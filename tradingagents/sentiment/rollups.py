"""Build and roll up hierarchical sentiment summaries (hour → day → week → month)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from tradingagents.agents.schemas import SentimentBand
from tradingagents.sentiment.schemas import (
    HorizonSentiment,
    PeriodSummary,
    StoredArticle,
    TickerSentimentBook,
)
from tradingagents.sentiment.store import SentimentStore

EVENT_WEIGHT = {
    "earnings": 1.3,
    "macro": 1.2,
    "regulatory": 1.2,
    "product": 1.1,
    "rumor": 0.8,
    "opinion": 0.6,
    "other": 1.0,
}


def score_to_band(score: float) -> SentimentBand:
    if score >= 6.5:
        return SentimentBand.BULLISH
    if score >= 5.5:
        return SentimentBand.MILDLY_BULLISH
    if score >= 4.5:
        return SentimentBand.NEUTRAL
    if score >= 3.5:
        return SentimentBand.MILDLY_BEARISH
    return SentimentBand.BEARISH


def _article_weight(article: StoredArticle) -> float:
    base = (
        max(0.1, article.importance_score)
        if article.importance_score is not None
        else max(0.1, article.rule_score * 10)
    )
    event_key = article.event_type.value if article.event_type else "other"
    return base * EVENT_WEIGHT.get(event_key, 1.0)


def _article_sentiment_value(article: StoredArticle) -> float:
    if article.article_sentiment is not None:
        return article.article_sentiment
    engagement = article.engagement or {}
    tag = (engagement.get("sentiment_tag") or engagement.get("av_sentiment_label") or "").lower()
    if tag == "bullish":
        return 7.0
    if tag == "bearish":
        return 3.0
    return 5.0


def _compute_confidence(item_count: int, source_count: int) -> Literal["low", "medium", "high"]:
    if item_count < 3:
        return "low"
    if item_count >= 10 and source_count >= 2:
        return "high"
    if item_count >= 5:
        return "medium"
    return "low"


def aggregate_articles(articles: list[StoredArticle]) -> tuple[float, list[str]]:
    """Weighted mean sentiment score and top headlines."""
    if not articles:
        return 5.0, []
    weighted_sum = 0.0
    weight_total = 0.0
    ranked = sorted(
        articles,
        key=lambda a: _article_weight(a) * _article_sentiment_value(a),
        reverse=True,
    )
    for article in articles:
        w = _article_weight(article)
        weighted_sum += _article_sentiment_value(article) * w
        weight_total += w
    score = weighted_sum / weight_total if weight_total else 5.0
    headlines = [a.title.strip() for a in ranked[:5] if a.title.strip()]
    return round(score, 2), headlines


def hour_key(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H")


def day_key(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")


def week_of_month_key(dt: datetime) -> str:
    """Month-relative week slot: YYYY-MM-W1 .. W5 (days 1-7 → W1, etc.)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    week_num = min(5, (dt.day - 1) // 7 + 1)
    return f"{dt.strftime('%Y-%m')}-W{week_num}"


def month_key(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m")


def _extract_themes(articles: list[StoredArticle], limit: int = 5) -> list[str]:
    themes: list[str] = []
    seen: set[str] = set()
    for article in sorted(articles, key=_article_weight, reverse=True):
        snippet = (article.score_rationale or article.title or "").strip()
        if not snippet:
            continue
        # Keep short theme phrases
        theme = snippet.split(".")[0].strip()[:80]
        key = theme.lower()
        if key in seen:
            continue
        seen.add(key)
        themes.append(theme)
        if len(themes) >= limit:
            break
    return themes


def build_hour_summary(
    ticker: str,
    articles: list[StoredArticle],
    *,
    when: Optional[datetime] = None,
) -> PeriodSummary:
    """Collapse the current fetch batch into one hour bucket summary."""
    when = when or datetime.now(timezone.utc)
    score, headlines = aggregate_articles(articles)
    source_mix: dict[str, int] = {}
    for a in articles:
        source_mix[a.source] = source_mix.get(a.source, 0) + 1
    themes = _extract_themes(articles)
    band = score_to_band(score)
    conf = _compute_confidence(len(articles), len(source_mix))
    mix_txt = ", ".join(f"{k}={v}" for k, v in sorted(source_mix.items())) or "none"
    theme_txt = "; ".join(themes[:3]) if themes else "no clear theme"
    summary = (
        f"{band.value} {score:.1f}/10 · {len(articles)} items ({mix_txt}) · {theme_txt}"
    )
    return PeriodSummary(
        level="hour",
        key=hour_key(when),
        score=score,
        band=band,
        confidence=conf,
        summary=summary,
        themes=themes,
        headlines=headlines,
        source_mix=source_mix,
        item_count=len(articles),
        updated_at=datetime.now(timezone.utc),
    )


def _merge_child_summaries(
    *,
    level: Literal["day", "week", "month"],
    key: str,
    children: list[PeriodSummary],
    prior: Optional[PeriodSummary] = None,
) -> PeriodSummary:
    # Ignore empty placeholders so they don't pull scores toward 5.0
    children = [c for c in children if c.item_count > 0]
    if not children:
        return PeriodSummary(level=level, key=key, updated_at=datetime.now(timezone.utc))

    total_weight = sum(c.item_count for c in children)
    score = sum(c.score * c.item_count for c in children) / total_weight
    score = round(score, 2)
    source_mix: dict[str, int] = {}
    themes: list[str] = []
    headlines: list[str] = []
    seen_theme: set[str] = set()
    for child in sorted(children, key=lambda c: c.key):
        for src, n in child.source_mix.items():
            source_mix[src] = source_mix.get(src, 0) + n
        for theme in child.themes:
            low = theme.lower()
            if low not in seen_theme:
                seen_theme.add(low)
                themes.append(theme)
        for h in child.headlines:
            if h not in headlines:
                headlines.append(h)
    themes = themes[:6]
    headlines = headlines[:5]
    item_count = sum(c.item_count for c in children)
    band = score_to_band(score)
    conf = _compute_confidence(item_count, len(source_mix))
    trend = None
    if prior is not None:
        trend = round(score - prior.score, 2)

    child_bits = " | ".join(c.summary for c in children[-5:] if c.summary)
    mix_txt = ", ".join(f"{k}={v}" for k, v in sorted(source_mix.items())) or "none"
    summary = (
        f"{band.value} {score:.1f}/10 across {len(children)} {children[0].level}s "
        f"· {item_count} items ({mix_txt})"
    )
    if themes:
        summary += f" · themes: {'; '.join(themes[:3])}"
    if child_bits and level in ("day", "week"):
        summary = summary[:220]
        if len(child_bits) > 180:
            child_bits = child_bits[:177] + "…"
        summary = f"{summary}\n  ↳ {child_bits}"

    return PeriodSummary(
        level=level,
        key=key,
        score=score,
        band=band,
        confidence=conf,
        summary=summary[:600],
        themes=themes,
        headlines=headlines,
        source_mix=source_mix,
        item_count=item_count,
        trend_vs_prior=trend,
        updated_at=datetime.now(timezone.utc),
    )


def _prior_key(level: str, key: str) -> Optional[str]:
    try:
        if level == "day":
            dt = datetime.strptime(key, "%Y-%m-%d")
            return (dt - timedelta(days=1)).strftime("%Y-%m-%d")
        if level == "week":
            # 2026-07-W2 → previous week slot (W5 when stepping back from W1)
            month, week = key.rsplit("-W", 1)
            w = int(week)
            if w > 1:
                return f"{month}-W{w - 1}"
            ym = datetime.strptime(month + "-01", "%Y-%m-%d")
            prev = ym - timedelta(days=1)
            # Prefer W5 if that month had days 29–31, else W4
            return f"{prev.strftime('%Y-%m')}-W5"
        if level == "month":
            dt = datetime.strptime(key + "-01", "%Y-%m-%d")
            prev = (dt.replace(day=1) - timedelta(days=1))
            return prev.strftime("%Y-%m")
    except (ValueError, TypeError):
        return None
    return None


def rollup_from_hour(book: TickerSentimentBook, hour_key_str: str) -> None:
    """Recompute only the day/week/month ancestors of one hour key.

    Leaves older parent summaries frozen when their child hours are trimmed,
    so retention caps do not silently rewrite incomplete history.
    """
    dkey = hour_key_str[:10]
    hours = [h for k, h in book.hours.items() if k.startswith(dkey)]
    prior_day = book.days.get(_prior_key("day", dkey) or "")
    if hours:
        book.days[dkey] = _merge_child_summaries(
            level="day",
            key=dkey,
            children=sorted(hours, key=lambda h: h.key),
            prior=prior_day,
        )

    try:
        dt = datetime.strptime(dkey, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return
    wkey = week_of_month_key(dt)
    days_in_week = []
    for day_k, day in book.days.items():
        try:
            day_dt = datetime.strptime(day_k, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if week_of_month_key(day_dt) == wkey:
            days_in_week.append(day)
    prior_week = book.weeks.get(_prior_key("week", wkey) or "")
    # If prior W5 missing, fall back to W4 for trend
    if prior_week is None and wkey.endswith("-W1"):
        month = wkey.rsplit("-W", 1)[0]
        ym = datetime.strptime(month + "-01", "%Y-%m-%d") - timedelta(days=1)
        prior_week = book.weeks.get(f"{ym.strftime('%Y-%m')}-W4")
    if days_in_week:
        book.weeks[wkey] = _merge_child_summaries(
            level="week",
            key=wkey,
            children=sorted(days_in_week, key=lambda d: d.key),
            prior=prior_week,
        )

    mkey = wkey[:7]
    weeks_in_month = [w for k, w in book.weeks.items() if k.startswith(mkey)]
    prior_month = book.months.get(_prior_key("month", mkey) or "")
    if weeks_in_month:
        book.months[mkey] = _merge_child_summaries(
            level="month",
            key=mkey,
            children=sorted(weeks_in_month, key=lambda w: w.key),
            prior=prior_month,
        )


def update_hierarchy(
    ticker: str,
    articles: list[StoredArticle],
    *,
    store: Optional[SentimentStore] = None,
    when: Optional[datetime] = None,
) -> TickerSentimentBook:
    """Write/update hour summaries keyed by publish time, then roll ancestors."""
    store = store or SentimentStore()
    when = when or datetime.now(timezone.utc)
    book = store.load_book(ticker)

    # Group by publish hour (fallback: wall clock) so history is calendar-true.
    by_hour: dict[str, list[StoredArticle]] = {}
    for article in articles:
        dt = article.published_at or when
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        by_hour.setdefault(hour_key(dt), []).append(article)

    if not by_hour:
        # Still touch the current hour so empty fetches don't invent fake weight.
        by_hour[hour_key(when)] = []

    touched_hours: list[str] = []
    for hkey, group in by_hour.items():
        try:
            hour_dt = datetime.strptime(hkey, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
        except ValueError:
            hour_dt = when
        if not group:
            continue
        hour = build_hour_summary(ticker, group, when=hour_dt)
        existing = book.hours.get(hkey)
        if existing and existing.item_count:
            hour.trend_vs_prior = round(hour.score - existing.score, 2)
        book.hours[hkey] = hour
        touched_hours.append(hkey)

    for hkey in touched_hours:
        rollup_from_hour(book, hkey)

    store.save_book(book)
    return book


def book_to_horizons(ticker: str, book: TickerSentimentBook, trade_date: str) -> list[HorizonSentiment]:
    """Expose day/week/month as HorizonSentiment for divergence/outcomes."""
    now = datetime.now(timezone.utc)
    out: list[HorizonSentiment] = []
    pairs = [
        ("daily", book.days.get(trade_date) or _latest(book.days)),
        ("weekly", _latest(book.weeks)),
        ("monthly", _latest(book.months)),
    ]
    for horizon, summary in pairs:
        if summary is None:
            continue
        out.append(
            HorizonSentiment(
                ticker=ticker,
                horizon=horizon,  # type: ignore[arg-type]
                period_end_date=trade_date,
                overall_score=summary.score,
                overall_band=summary.band,
                confidence=summary.confidence,
                article_count=summary.item_count,
                source_diversity=len(summary.source_mix),
                trend_vs_prior=summary.trend_vs_prior,
                computed_at=summary.updated_at or now,
                summary=summary.summary,
            )
        )
    return out


def _latest(bucket: dict[str, PeriodSummary]) -> Optional[PeriodSummary]:
    if not bucket:
        return None
    return bucket[sorted(bucket.keys())[-1]]


def format_hierarchy_block(book: TickerSentimentBook, *, max_hours: int = 12) -> str:
    """Render the hierarchy for the sentiment analyst context window."""
    lines = ["## Hierarchical sentiment context (hour → day → week → month)"]

    hour_keys = sorted(book.hours.keys())[-max_hours:]
    if hour_keys:
        lines.append("### Hours (recent)")
        for key in hour_keys:
            h = book.hours[key]
            lines.append(f"- **{key}Z**: {h.summary}")
            if h.headlines:
                lines.append(f"  - headlines: {'; '.join(h.headlines[:3])}")
    else:
        lines.append("### Hours\n- (none yet)")

    day_keys = sorted(book.days.keys())[-7:]
    if day_keys:
        lines.append("### Days")
        for key in day_keys:
            d = book.days[key]
            trend = ""
            if d.trend_vs_prior is not None:
                arrow = "↑" if d.trend_vs_prior > 0.1 else "↓" if d.trend_vs_prior < -0.1 else "→"
                trend = f" · vs prior {arrow} ({d.trend_vs_prior:+.2f})"
            lines.append(
                f"- **{key}**: **{d.band.value}** {d.score:.1f}/10 · "
                f"conf {d.confidence}{trend}"
            )
            if d.summary:
                lines.append(f"  - {d.summary.splitlines()[0]}")

    week_keys = sorted(book.weeks.keys())[-4:]
    if week_keys:
        lines.append("### Weeks (month slots W1–W5)")
        for key in week_keys:
            w = book.weeks[key]
            lines.append(
                f"- **{key}**: **{w.band.value}** {w.score:.1f}/10 · "
                f"{w.item_count} items · conf {w.confidence}"
            )
            if w.themes:
                lines.append(f"  - themes: {'; '.join(w.themes[:4])}")

    month_keys = sorted(book.months.keys())[-6:]
    if month_keys:
        lines.append("### Months")
        for key in month_keys:
            m = book.months[key]
            lines.append(
                f"- **{key}**: **{m.band.value}** {m.score:.1f}/10 · "
                f"{m.item_count} items · conf {m.confidence}"
            )
            if m.themes:
                lines.append(f"  - themes: {'; '.join(m.themes[:4])}")

    return "\n".join(lines)


# Back-compat aliases used by older tests / callers
def format_horizon_block(horizons: list[HorizonSentiment]) -> str:
    if not horizons:
        return "<no horizon sentiment data available>"
    lines = ["## Multi-horizon sentiment context"]
    for h in horizons:
        trend = ""
        if h.trend_vs_prior is not None:
            arrow = "↑" if h.trend_vs_prior > 0.1 else "↓" if h.trend_vs_prior < -0.1 else "→"
            trend = f" · trend vs prior {arrow} ({h.trend_vs_prior:+.2f})"
        lines.append(
            f"- **{h.horizon.capitalize()}** (ending {h.period_end_date}): "
            f"**{h.overall_band.value}** {h.overall_score:.1f}/10 "
            f"· {h.article_count} items · confidence {h.confidence}{trend}"
        )
        if h.summary:
            lines.append(f"  - {h.summary.splitlines()[0]}")
    return "\n".join(lines)


def compute_horizon_sentiment(
    ticker: str,
    horizon: Literal["daily", "weekly", "monthly", "quarterly"],
    period_end_date: str,
    *,
    store: Optional[SentimentStore] = None,
) -> HorizonSentiment:
    """Compatibility wrapper — reads from the hierarchy book."""
    store = store or SentimentStore()
    book = store.load_book(ticker)
    horizons = book_to_horizons(ticker, book, period_end_date)
    for h in horizons:
        if h.horizon == horizon or (horizon == "quarterly" and h.horizon == "monthly"):
            return h
    return HorizonSentiment(
        ticker=ticker,
        horizon=horizon,
        period_end_date=period_end_date,
        overall_score=5.0,
        overall_band=SentimentBand.NEUTRAL,
        confidence="low",
        article_count=0,
        source_diversity=0,
        computed_at=datetime.now(timezone.utc),
    )


def compute_all_horizons(
    ticker: str,
    period_end_date: str,
    *,
    store: Optional[SentimentStore] = None,
) -> list[HorizonSentiment]:
    store = store or SentimentStore()
    book = store.load_book(ticker)
    return book_to_horizons(ticker, book, period_end_date)
