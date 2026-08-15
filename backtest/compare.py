"""Compare two backtest runs — the A/B half of validation.

A single backtest tells you what a pipeline returned. It cannot tell you
whether a change helped, which is the only question that matters when
deciding to ship one. This diffs two ``backtest_report.json`` files and
reports the differences that would actually change that decision.

The honest part of this module is the significance warning. Agent pipelines
are stochastic and trading days are few, so a 3% return difference over 20
days is noise wearing a suit. ``paired_days`` counts the days both runs
actually traded, and the summary refuses to call a winner when the sample is
too small to support one — the failure mode this is built against is reading
a lucky run as evidence and shipping on it.

    python -m backtest.compare before.json after.json
    python -m backtest.compare before.json after.json --min-days 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# Below this many paired trading days, differences are not interpretable.
DEFAULT_MIN_DAYS = 30


@dataclass
class RunSummary:
    """The comparable facts from one backtest report."""

    label: str
    ticker: str
    model: str
    analysts: List[str]
    n_days: int
    total_return_pct: float
    max_drawdown_pct: float
    accuracy: Dict[str, Optional[float]]
    rating_counts: Dict[str, int]
    day_returns: Dict[str, Optional[float]]
    scored_days: int

    @classmethod
    def load(cls, path: Path) -> "RunSummary":
        data = json.loads(path.read_text(encoding="utf-8"))
        day_returns = {
            day["trade_date"]: day.get("raw_return")
            for day in data.get("day_results", [])
        }
        scored = sum(
            1 for day in data.get("day_results", [])
            if day.get("correct") is not None
        )
        return cls(
            label=path.parent.name or path.stem,
            ticker=data.get("ticker", "?"),
            model=data.get("model", "?"),
            analysts=data.get("analysts", []),
            n_days=data.get("n_days", 0),
            total_return_pct=data.get("total_return_pct", 0.0),
            max_drawdown_pct=data.get("max_drawdown_pct", 0.0),
            accuracy=data.get("accuracy", {}),
            rating_counts=data.get("rating_counts", {}),
            day_returns=day_returns,
            scored_days=scored,
        )


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _fmt_rate(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def paired_day_returns(
    before: RunSummary, after: RunSummary
) -> List[tuple[str, float, float]]:
    """Days both runs scored, so the comparison is like-for-like."""
    pairs = []
    for day, before_return in sorted(before.day_returns.items()):
        after_return = after.day_returns.get(day)
        if before_return is not None and after_return is not None:
            pairs.append((day, before_return, after_return))
    return pairs


def compare(
    before: RunSummary,
    after: RunSummary,
    min_days: int = DEFAULT_MIN_DAYS,
) -> str:
    """Render the comparison, leading with whether it can be believed."""
    lines: List[str] = [
        "",
        "Backtest comparison",
        "=" * 72,
        f"  before: {before.label}  ({before.model}, analysts={','.join(before.analysts)})",
        f"  after:  {after.label}  ({after.model}, analysts={','.join(after.analysts)})",
        "",
    ]

    if before.ticker != after.ticker:
        lines.append(
            f"  WARNING: different tickers ({before.ticker} vs {after.ticker}) — "
            f"these runs are not comparable."
        )
        lines.append("")

    pairs = paired_day_returns(before, after)
    lines += [
        f"{'metric':<26} {'before':>12} {'after':>12} {'delta':>12}",
        "-" * 72,
        f"{'total return':<26} {_fmt_pct(before.total_return_pct):>12} "
        f"{_fmt_pct(after.total_return_pct):>12} "
        f"{_fmt_pct(after.total_return_pct - before.total_return_pct):>12}",
        f"{'max drawdown':<26} {_fmt_pct(before.max_drawdown_pct):>12} "
        f"{_fmt_pct(after.max_drawdown_pct):>12} "
        f"{_fmt_pct(after.max_drawdown_pct - before.max_drawdown_pct):>12}",
    ]

    for key in ("overall", "long", "short"):
        b = before.accuracy.get(key)
        a = after.accuracy.get(key)
        delta = (
            f"{(a - b):+.0%}" if isinstance(a, (int, float)) and isinstance(b, (int, float))
            else "n/a"
        )
        lines.append(
            f"{'accuracy (' + key + ')':<26} {_fmt_rate(b):>12} {_fmt_rate(a):>12} {delta:>12}"
        )

    lines.append(
        f"{'scored days':<26} {before.scored_days:>12} {after.scored_days:>12} "
        f"{after.scored_days - before.scored_days:>+12}"
    )

    # Rating mix. A pipeline that simply trades more is not a better pipeline;
    # it is a different one, and its return difference is mostly exposure.
    lines += ["", "Rating mix", "-" * 72]
    all_ratings = sorted(set(before.rating_counts) | set(after.rating_counts))
    for rating in all_ratings:
        b = before.rating_counts.get(rating, 0)
        a = after.rating_counts.get(rating, 0)
        lines.append(f"  {rating:<22} {b:>12} {a:>12} {a - b:>+12}")

    hold_before = before.rating_counts.get("Hold", 0)
    hold_after = after.rating_counts.get("Hold", 0)
    if hold_before != hold_after:
        lines.append(
            f"  Note: Hold count moved {hold_after - hold_before:+d}. A change in how "
            f"often the desk declines to trade shifts total return through exposure, "
            f"not through better calls."
        )

    # Paired-day view: the only like-for-like read available.
    lines += ["", "Paired days", "-" * 72]
    if pairs:
        deltas = [a - b for _, b, a in pairs]
        better = sum(1 for d in deltas if d > 0)
        worse = sum(1 for d in deltas if d < 0)
        mean_delta = statistics.fmean(deltas)
        lines.append(f"  {len(pairs)} days scored by both runs")
        lines.append(f"  after better on {better}, worse on {worse}")
        lines.append(f"  mean per-day return delta: {mean_delta:+.3%}")
        if len(deltas) > 1:
            stdev = statistics.stdev(deltas)
            lines.append(f"  stdev of per-day delta:    {stdev:.3%}")
            # Deliberately not called a p-value. It is a crude effect-size
            # ratio, and presenting it as a significance test would invite
            # exactly the false confidence this module exists to prevent.
            ratio_text = (
                "consistent (zero spread)"
                if stdev == 0 and mean_delta != 0
                else f"{_effect_ratio(mean_delta, stdev):.2f}"
            )
            lines.append(
                f"  mean/stdev ratio:          {ratio_text} "
                f"(rough effect size, not a significance test)"
            )
    else:
        lines.append("  No days were scored by both runs — nothing is comparable.")

    lines += ["", "Verdict", "-" * 72]
    lines += _verdict(before, after, pairs, min_days)
    return "\n".join(lines)


def _effect_ratio(mean_delta: float, stdev: float) -> float:
    """Mean delta relative to its spread.

    Zero spread with a non-zero mean is the *strongest* signal available — the
    change helped on every single paired day — so it returns infinity rather
    than the 0.0 that a naive ``mean / stdev`` guard produces. Reading a
    perfectly consistent improvement as "no clear difference" is precisely
    backwards.
    """
    if stdev > 0:
        return abs(mean_delta) / stdev
    return float("inf") if mean_delta != 0 else 0.0


def _verdict(
    before: RunSummary,
    after: RunSummary,
    pairs: List[tuple[str, float, float]],
    min_days: int,
) -> List[str]:
    """State plainly whether this comparison can support a decision."""
    if not pairs:
        return [
            "  INCONCLUSIVE — no overlapping scored days. Re-run both over the "
            "same date range before comparing.",
        ]

    if len(pairs) < min_days:
        return [
            f"  INCONCLUSIVE — {len(pairs)} paired days is below the {min_days}-day "
            f"minimum.",
            "  Agent pipelines are stochastic and trading days are few. A return "
            "difference over this sample is not distinguishable from luck, in "
            "either direction.",
            f"  Re-run both arms over at least {min_days} days before drawing a "
            f"conclusion.",
        ]

    deltas = [a - b for _, b, a in pairs]
    mean_delta = statistics.fmean(deltas)
    stdev = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    ratio = _effect_ratio(mean_delta, stdev)

    if ratio < 0.2:
        return [
            f"  NO CLEAR DIFFERENCE — mean per-day delta {mean_delta:+.3%} is small "
            f"against a {stdev:.3%} spread.",
            "  The change is not measurably better or worse on returns. Decide it "
            "on other grounds (cost, latency, behavioural evals).",
        ]

    direction = "better" if mean_delta > 0 else "worse"
    return [
        f"  LEANS {direction.upper()} — mean per-day delta {mean_delta:+.3%} over "
        f"{len(pairs)} paired days (spread {stdev:.3%}).",
        "  This is suggestive, not conclusive. Confirm on a second date range "
        "before shipping on it; a single window can favour either arm by chance.",
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="backtest.compare",
        description="Compare two backtest_report.json runs (A/B validation)",
    )
    parser.add_argument("before", type=Path, help="Baseline backtest_report.json")
    parser.add_argument("after", type=Path, help="Candidate backtest_report.json")
    parser.add_argument(
        "--min-days", type=int, default=DEFAULT_MIN_DAYS,
        help=f"Paired days required to draw a conclusion (default {DEFAULT_MIN_DAYS})",
    )
    args = parser.parse_args(argv)

    for path in (args.before, args.after):
        if not path.exists():
            print(f"No such report: {path}", file=sys.stderr)
            return 2

    print(compare(
        RunSummary.load(args.before),
        RunSummary.load(args.after),
        min_days=args.min_days,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
