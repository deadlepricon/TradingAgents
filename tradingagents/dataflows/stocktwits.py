"""StockTwits public symbol-stream fetcher.

StockTwits exposes a per-symbol message stream at
``api.stocktwits.com/api/2/streams/symbol/{ticker}.json`` that requires no
API key, no OAuth, and no registration. Each message includes a
user-labeled sentiment field (``Bullish``/``Bearish``/null), the message
body, timestamp, and posting user.

The function is deliberately self-contained: short timeout, graceful
degradation on any HTTP or parse failure, and a string return type so
the calling agent gets a uniform interface regardless of whether the
network call succeeded.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tradingagents.dataflows.symbol_utils import stocktwits_symbol

logger = logging.getLogger(__name__)

_API = "https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
_UA = "tradingagents/0.2 (+https://github.com/TauricResearch/TradingAgents)"


def _load_stocktwits_messages(
    ticker: str,
    timeout: float = 10.0,
) -> tuple[str, list] | tuple[str, None]:
    """Fetch raw message list; returns (resolved_symbol, messages) or (_, None)."""
    resolved = stocktwits_symbol(ticker)
    url = _API.format(ticker=resolved)
    req = Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (HTTPError, URLError, json.JSONDecodeError, TimeoutError) as exc:
        logger.warning(
            "StockTwits fetch failed for %s (queried as %s): %s",
            ticker, resolved, exc,
        )
        return resolved, None

    messages = data.get("messages", []) if isinstance(data, dict) else []
    return resolved, messages


def fetch_stocktwits_messages_raw(
    ticker: str,
    limit: int = 30,
    timeout: float = 10.0,
) -> list[dict]:
    """Return structured StockTwits messages for sentiment ingestion."""
    resolved, messages = _load_stocktwits_messages(ticker, timeout=timeout)
    if not messages:
        return []

    results = []
    for m in messages[:limit]:
        created = m.get("created_at", "")
        user = (m.get("user") or {}).get("username", "?")
        entities = m.get("entities") or {}
        sentiment_obj = entities.get("sentiment") or {}
        sentiment = sentiment_obj.get("basic") if isinstance(sentiment_obj, dict) else None
        body = (m.get("body") or "").replace("\n", " ").strip()
        pub_date = None
        if created:
            try:
                pub_date = datetime.fromisoformat(created.replace("Z", "+00:00"))
            except ValueError:
                pass
        results.append({
            "title": f"@{user}: {body[:120]}",
            "summary": body,
            # Unique per message — the symbol stream URL alone collides for all posts.
            "url": (
                f"https://stocktwits.com/{resolved}/message/{m.get('id')}"
                if m.get("id") is not None
                else f"https://stocktwits.com/{resolved}/message/{user}/{created}"
            ),
            "publisher": "StockTwits",
            "pub_date": pub_date,
            "engagement": {
                "sentiment_tag": sentiment,
                "username": user,
                "message_id": m.get("id"),
            },
        })
    return results


def format_stocktwits_raw(messages: list[dict], ticker: str) -> str:
    """Format structured StockTwits rows (from ``fetch_stocktwits_messages_raw``)."""
    if not messages:
        return f"<no StockTwits messages found for ${ticker.upper()}>"

    lines = []
    bullish = bearish = unlabeled = 0
    for m in messages:
        eng = m.get("engagement") or {}
        sentiment = eng.get("sentiment_tag")
        user = eng.get("username") or "?"
        pub = m.get("pub_date")
        created = pub.isoformat() if hasattr(pub, "isoformat") else (pub or "")
        body = (m.get("summary") or "").replace("\n", " ").strip()
        if len(body) > 280:
            body = body[:280] + "…"

        if sentiment == "Bullish":
            bullish += 1
            tag = "Bullish"
        elif sentiment == "Bearish":
            bearish += 1
            tag = "Bearish"
        else:
            unlabeled += 1
            tag = "no-label"
        lines.append(f"[{created} · @{user} · {tag}] {body}")

    total = bullish + bearish + unlabeled
    bull_pct = round(100 * bullish / total) if total else 0
    bear_pct = round(100 * bearish / total) if total else 0
    summary = (
        f"Bullish: {bullish} ({bull_pct}%) · "
        f"Bearish: {bearish} ({bear_pct}%) · "
        f"Unlabeled: {unlabeled} · "
        f"Total: {total} most-recent messages"
    )
    return summary + "\n\n" + "\n".join(lines)


def fetch_stocktwits_messages(ticker: str, limit: int = 30, timeout: float = 10.0) -> str:
    """Fetch recent StockTwits messages for ``ticker`` and return them as a
    formatted plaintext block ready for prompt injection.

    Returns a placeholder string when the endpoint is unreachable, the
    symbol has no messages, or the response shape is unexpected — the
    caller never has to special-case None or exceptions.
    """
    resolved, messages = _load_stocktwits_messages(ticker, timeout=timeout)
    if messages is None:
        return f"<stocktwits unavailable for {ticker.upper()} (queried as {resolved})>"
    if not messages:
        return f"<no StockTwits messages found for ${resolved}>"

    lines = []
    bullish = bearish = unlabeled = 0
    for m in messages[:limit]:
        created = m.get("created_at", "")
        user = (m.get("user") or {}).get("username", "?")
        entities = m.get("entities") or {}
        sentiment_obj = entities.get("sentiment") or {}
        sentiment = sentiment_obj.get("basic") if isinstance(sentiment_obj, dict) else None
        body = (m.get("body") or "").replace("\n", " ").strip()
        if len(body) > 280:
            body = body[:280] + "…"

        if sentiment == "Bullish":
            bullish += 1
            tag = "Bullish"
        elif sentiment == "Bearish":
            bearish += 1
            tag = "Bearish"
        else:
            unlabeled += 1
            tag = "no-label"
        lines.append(f"[{created} · @{user} · {tag}] {body}")

    total = bullish + bearish + unlabeled
    bull_pct = round(100 * bullish / total) if total else 0
    bear_pct = round(100 * bearish / total) if total else 0
    summary = (
        f"Bullish: {bullish} ({bull_pct}%) · "
        f"Bearish: {bearish} ({bear_pct}%) · "
        f"Unlabeled: {unlabeled} · "
        f"Total: {total} most-recent messages"
    )
    return summary + "\n\n" + "\n".join(lines)
