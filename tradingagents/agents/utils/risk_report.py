"""Deterministic portfolio risk report.

The Aggressive / Conservative / Neutral debate spent three LLM calls arguing
about risk while having no access to cash, exposure, concentration, or
correlation — so it argued in the abstract, and every decision that actually
constrained risk was made in code afterwards (position caps and the gross
short cap in hedge_fund.manager, stop levels in hedge_fund.trade_rules).

This computes the real numbers instead. It is injected into the red team and
the instrument PM so the adversarial pass can object to concrete exposure
rather than to a hypothetical, and costs nothing per cycle.

Correlation here is deliberately crude: a shared-prefix / same-asset-class
heuristic rather than a returns covariance. It exists to catch the obvious
failure — a "diversified" book that is four ways long the same trade — not to
price risk. It is labelled as such in the output so no agent over-reads it.
"""

from __future__ import annotations

from typing import Dict, List, Optional

_CRYPTO_SUFFIXES = ("-USD", "-BTC", "-ETH", "-USDT", "-EUR", "-GBP")


def _asset_class(ticker: str) -> str:
    upper = ticker.upper()
    if any(upper.endswith(s) for s in _CRYPTO_SUFFIXES):
        return "crypto"
    return "equity"


def _concentration_note(
    exposures: Dict[str, float],
    total: float,
    max_position_pct: Optional[float],
) -> List[str]:
    if not exposures or total <= 0:
        return []
    notes: List[str] = []
    largest, largest_value = max(exposures.items(), key=lambda kv: kv[1])
    largest_pct = largest_value / total * 100
    notes.append(
        f"- Largest single position: {largest} at {largest_pct:.1f}% of portfolio"
    )
    if max_position_pct is not None and largest_pct >= max_position_pct * 0.9:
        notes.append(
            f"  WARNING: within 10% of the {max_position_pct:.0f}% single-position cap."
        )

    by_class: Dict[str, float] = {}
    for ticker, value in exposures.items():
        by_class[_asset_class(ticker)] = by_class.get(_asset_class(ticker), 0.0) + value
    if len(by_class) > 1 or len(exposures) > 1:
        parts = [
            f"{cls} {value / total * 100:.1f}%" for cls, value in sorted(by_class.items())
        ]
        notes.append(f"- Exposure by asset class: {', '.join(parts)}")

    # Concentration is measured against gross exposure, not portfolio value:
    # the question is "how much of the risk I am actually running sits in one
    # place", and a book that is 90% cash would otherwise never flag.
    gross = sum(exposures.values())
    dominant_class, dominant_value = max(by_class.items(), key=lambda kv: kv[1])
    dominant_pct = (dominant_value / gross * 100) if gross > 0 else 0.0
    if len(exposures) > 1 and dominant_pct >= 60:
        notes.append(
            f"  WARNING: {dominant_pct:.1f}% of gross exposure sits in a single "
            f"asset class ({dominant_class}). Positions there will tend to move "
            f"together; this book is less diversified than the position count "
            f"suggests."
        )
    return notes


def build_risk_report(
    snapshot: dict,
    *,
    max_position_pct: Optional[float] = None,
    max_gross_short_pct: Optional[float] = None,
) -> str:
    """Render the portfolio's actual risk position as markdown.

    ``snapshot`` is the output of ``hedge_fund.portfolio.Portfolio.snapshot()``.
    Returns an empty string when there is no portfolio to describe, so the CLI
    path renders nothing rather than an empty header.
    """
    if not snapshot:
        return ""

    total = snapshot.get("total_value") or 0.0
    if total <= 0:
        return ""

    cash = snapshot.get("cash") or 0.0
    longs = snapshot.get("positions", {}) or {}
    shorts = snapshot.get("short_positions", {}) or {}
    long_value = sum(p.get("market_value") or 0.0 for p in longs.values())
    short_liability = snapshot.get("total_short_liability") or sum(
        p.get("liability") or 0.0 for p in shorts.values()
    )
    gross = long_value + short_liability
    net = long_value - short_liability

    lines = [
        "### Portfolio risk position (computed)",
        f"- Total value: ${total:,.2f} | Cash: ${cash:,.2f} ({cash / total * 100:.1f}%)",
        f"- Gross exposure: {gross / total * 100:.1f}% "
        f"| Net exposure: {net / total * 100:+.1f}%",
        f"- Open positions: {len(longs)} long, {len(shorts)} short",
    ]

    realized = snapshot.get("realized_pnl")
    if realized is not None:
        lines.append(f"- Realized P&L to date: ${realized:+,.2f}")

    unrealized = [
        p.get("unrealized_pnl") or 0.0
        for p in list(longs.values()) + list(shorts.values())
    ]
    if unrealized:
        lines.append(f"- Open unrealized P&L: ${sum(unrealized):+,.2f}")
        losers = [
            t
            for t, p in list(longs.items()) + list(shorts.items())
            if (p.get("unrealized_pct") or 0.0) <= -5.0
        ]
        if losers:
            lines.append(
                f"- Positions more than 5% underwater: {', '.join(sorted(losers))}"
            )

    exposures = {t: (p.get("market_value") or 0.0) for t, p in longs.items()}
    exposures.update({t: (p.get("liability") or 0.0) for t, p in shorts.items()})
    lines.extend(_concentration_note(exposures, total, max_position_pct))

    if max_gross_short_pct is not None and total > 0:
        short_pct = short_liability / total * 100
        cap_pct = max_gross_short_pct * 100
        lines.append(
            f"- Gross short: {short_pct:.1f}% of a {cap_pct:.0f}% cap"
        )
        if short_pct >= cap_pct * 0.9:
            lines.append("  WARNING: near the gross short cap; new shorts may be refused.")

    lines.append(
        "Correlation above is a crude asset-class heuristic, not a returns "
        "covariance. Treat it as a flag for an obviously undiversified book, "
        "not as a risk measurement."
    )
    return "\n".join(lines)
