"""Per-day markdown logs for backtest results."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from backtest.scoring import (
    accuracy_verdict_text,
    actual_direction,
    expected_direction,
    HOLD_RATINGS,
)

if TYPE_CHECKING:
    from backtest.runner import BacktestDayResult


def _fmt_price(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"${value:,.2f}"


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.2f}%"


def write_day_log(result: "BacktestDayResult", ticker: str, log_dir: Path) -> Path:
    """Write a human-readable markdown log for one backtest day."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{result.trade_date}.md"

    traded = (
        "yes" if result.traded
        else ("skipped (position open)" if result.skipped_entry else "no")
    )

    lines = [
        f"# Backtest Day — {ticker} — {result.trade_date}",
        "",
    ]

    if result.rating in HOLD_RATINGS:
        lines.extend([
            "## Summary",
            "",
            f"- **Rating:** Hold — stayed flat, no trade",
            f"- **Signal close ({result.trade_date}):** {_fmt_price(result.entry_price)}",
        ])
        if result.signal_exit_date and result.exit_price is not None:
            lines.append(
                f"- **Price 5 days later ({result.signal_exit_date}):** "
                f"{_fmt_price(result.exit_price)} ({_fmt_pct(result.price_change_pct)})"
            )
    else:
        expected = expected_direction(result.rating)
        actual = actual_direction(result.price_change_pct)
        verdict = accuracy_verdict_text(
            result.rating,
            result.price_change_pct,
            result.correct,
            score_method=result.score_method,
            score_detail=result.score_detail,
        )
        lines.extend([
            "## Accuracy Check",
            "",
            f"- **Rating:** {result.rating} (predict price goes **{expected}** over 5 days)",
            f"- **Take profit:** {_fmt_price(result.price_target)}",
            f"- **Stop loss:** {_fmt_price(result.stop_loss)}",
            f"- **Signal close on {result.trade_date}:** {_fmt_price(result.entry_price)}",
            f"- **Actual close on {result.signal_exit_date or 'n/a'}:** "
            f"{_fmt_price(result.exit_price)}",
            f"- **Price change (day 5):** {_fmt_pct(result.price_change_pct)} (went **{actual or 'n/a'}**)",
            f"- **Scoring method:** {result.score_method or 'n/a'}",
            f"- **Detail:** {result.score_detail or verdict}",
            f"- **Verdict:** {verdict}",
            "",
            "## Trade",
            "",
            f"- **Trade executed:** {traded}",
        ])
        if result.trade_side:
            lines.append(f"- **Side:** {result.trade_side}")
        if result.trade_pnl is not None:
            lines.append(f"- **Realized P&L:** ${result.trade_pnl:+,.2f}")

    lines.extend([
        "",
        "## Agent Decision (excerpt)",
        "",
        result.final_trade_decision_excerpt or "(no decision text)",
        "",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
