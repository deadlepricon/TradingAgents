"""Backtest report generation (markdown, JSON, CSV)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from backtest.config import BacktestConfig
from backtest.day_log import write_day_log
from backtest.runner import BacktestDayResult, BacktestRunResult
from backtest.scoring import (
    LONG_RATINGS,
    SHORT_RATINGS,
    HOLD_RATINGS,
    accuracy_verdict_text,
    expected_direction,
)


def _accuracy_stats(results: List[BacktestDayResult]) -> dict:
    holds = [r for r in results if r.rating in HOLD_RATINGS]
    scored = [
        r for r in results
        if r.rating not in HOLD_RATINGS and r.correct is not None
    ]
    correct = [r for r in scored if r.correct]
    longs = [r for r in scored if r.rating in LONG_RATINGS]
    shorts = [r for r in scored if r.rating in SHORT_RATINGS]

    def rate(subset: List[BacktestDayResult]) -> Optional[float]:
        if not subset:
            return None
        return sum(1 for r in subset if r.correct) / len(subset) * 100

    return {
        "total_days": len(results),
        "held_days": len(holds),
        "scored": len(scored),
        "correct": len(correct),
        "accuracy_pct": rate(scored),
        "long_accuracy_pct": rate(longs),
        "long_count": len(longs),
        "short_accuracy_pct": rate(shorts),
        "short_count": len(shorts),
    }


def _max_drawdown(equity_curve: List[tuple[str, float]]) -> float:
    if not equity_curve:
        return 0.0
    peak = equity_curve[0][1]
    max_dd = 0.0
    for _, eq in equity_curve:
        peak = max(peak, eq)
        if peak > 0:
            dd = (peak - eq) / peak * 100
            max_dd = max(max_dd, dd)
    return max_dd


def _rating_breakdown(results: List[BacktestDayResult]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    for r in results:
        counts[r.rating] += 1
    return dict(counts)


def write_reports(run: BacktestRunResult, output_dir: Optional[Path] = None) -> Path:
    """Write markdown, JSON, and CSV reports. Returns the output directory."""
    cfg = run.config
    out = output_dir or (
        cfg.results_dir
        / cfg.ticker.replace("/", "_")
        / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=True)

    day_log_dir = (
        cfg.results_dir / cfg.ticker.replace("/", "_") / "day_logs"
    )
    for result in run.day_results:
        write_day_log(result, cfg.ticker, day_log_dir)

    stats = _accuracy_stats(run.day_results)
    rating_counts = _rating_breakdown(run.day_results)
    max_dd = _max_drawdown(run.equity_curve)

    payload = {
        "ticker": cfg.ticker,
        "n_days": cfg.n_days,
        "holding_days": cfg.holding_days,
        "leverage": cfg.leverage,
        "model": cfg.model,
        "analysts": cfg.analysts,
        "dry_run": cfg.dry_run,
        "trading_days": run.trading_days,
        "starting_equity": run.starting_equity,
        "ending_equity": run.ending_equity,
        "total_return_pct": run.total_return_pct,
        "max_drawdown_pct": max_dd,
        "accuracy": stats,
        "rating_counts": rating_counts,
        "closed_trades": run.closed_trades,
        "day_logs_dir": str(day_log_dir),
        "day_results": [r.to_dict() for r in run.day_results],
    }

    json_path = out / "backtest_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out / "backtest_days.csv"
    if run.day_results:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=run.day_results[0].to_dict().keys())
            writer.writeheader()
            for row in run.day_results:
                writer.writerow(row.to_dict())

    md_lines = [
        f"# Backtest Report — {cfg.ticker}",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Configuration",
        "",
        f"- Ticker: **{cfg.ticker}**",
        f"- Days: **{cfg.n_days}**",
        f"- Holding period: **{cfg.holding_days}** trading days",
        f"- Leverage: **{cfg.leverage}x**",
        f"- Model: **{cfg.model}**",
        f"- Analysts: {', '.join(cfg.analysts)}",
        f"- Dry run: **{cfg.dry_run}**",
        "",
        "## Accuracy",
        "",
        (
            f"- {stats['total_days']} days scanned | {stats['held_days']} held (not scored) | "
            f"{stats['scored']} long/short signals | "
            f"{stats['correct']} correct ({stats['accuracy_pct']:.1f}%)"
            if stats["accuracy_pct"] is not None
            else (
                f"- {stats['total_days']} days scanned | "
                f"{stats['held_days']} held (not scored)"
            )
        ),
        "",
    ]

    if stats.get("long_count"):
        md_lines.append(
            f"- Long: {sum(1 for r in run.day_results if r.rating in LONG_RATINGS and r.correct)}"
            f"/{stats['long_count']} "
            f"({stats['long_accuracy_pct']:.1f}%)"
        )
    if stats.get("short_count"):
        md_lines.append(
            f"- Short: {sum(1 for r in run.day_results if r.rating in SHORT_RATINGS and r.correct)}"
            f"/{stats['short_count']} "
            f"({stats['short_accuracy_pct']:.1f}%)"
        )

    md_lines.extend([
        "",
        "## Portfolio",
        "",
        f"- Starting equity: **${run.starting_equity:,.2f}**",
        f"- Ending equity: **${run.ending_equity:,.2f}**",
        f"- Total return: **{run.total_return_pct:+.2f}%**",
        f"- Max drawdown: **{max_dd:.2f}%**",
        f"- Closed trades: **{len(run.closed_trades)}**",
        "",
    ])

    signals = [r for r in run.day_results if r.rating not in HOLD_RATINGS]
    if signals:
        md_lines.extend([
            "## Signal Accuracy (long/short only)",
            "",
            "Each row scores signals by scanning daily highs/lows for TP/SL hits "
            "within the 5-day window; if neither hits, day-5 direction is used.",
            "",
            "| Signal Date | Exit Date | Rating | TP | SL | Signal $ | Exit $ | Method | Verdict |",
            "|-------------|-----------|--------|----|----|----------|--------|--------|---------|",
        ])
        for r in signals:
            signal_p = f"${r.entry_price:,.2f}" if r.entry_price else "n/a"
            exit_p = f"${r.exit_price:,.2f}" if r.exit_price else "n/a"
            tp = f"${r.price_target:,.2f}" if r.price_target else "—"
            sl = f"${r.stop_loss:,.2f}" if r.stop_loss else "—"
            method = r.score_method or "n/a"
            if r.correct is True:
                verdict = "CORRECT"
            elif r.correct is False:
                verdict = "WRONG"
            else:
                verdict = "n/a"
            md_lines.append(
                f"| {r.trade_date} | {r.signal_exit_date or 'n/a'} | {r.rating} "
                f"| {tp} | {sl} | {signal_p} | {exit_p} | {method} | **{verdict}** |"
            )
        md_lines.append("")

    md_lines.extend([
        "## Rating Distribution",
        "",
    ])
    for rating, count in sorted(rating_counts.items()):
        md_lines.append(f"- {rating}: {count}")

    md_lines.extend([
        "",
        f"Per-day markdown logs: `{day_log_dir}`",
        "",
        "## Per-Day Results",
        "",
    ])
    md_lines.append(
        "| Date | Exit Date | Rating | TP | SL | Signal $ | Exit $ | Method | Result | P&L |"
    )
    md_lines.append(
        "|------|-----------|--------|----|----|----------|--------|--------|--------|-----|"
    )
    for r in run.day_results:
        signal_p = f"${r.entry_price:,.2f}" if r.entry_price is not None else "n/a"
        exit_p = f"${r.exit_price:,.2f}" if r.exit_price is not None else "n/a"
        exit_d = r.signal_exit_date or "n/a"
        tp = f"${r.price_target:,.2f}" if r.price_target else "—"
        sl = f"${r.stop_loss:,.2f}" if r.stop_loss else "—"
        method = r.score_method or "—"
        if r.rating in HOLD_RATINGS:
            result = "held"
        elif r.correct is True:
            result = "correct"
        elif r.correct is False:
            result = "wrong"
        else:
            result = "n/a"
        pnl = f"${r.trade_pnl:+.2f}" if r.trade_pnl is not None else "—"
        md_lines.append(
            f"| {r.trade_date} | {exit_d} | {r.rating} | {tp} | {sl} | {signal_p} | {exit_p} "
            f"| {method} | {result} | {pnl} |"
        )

    md_path = out / "backtest_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    latest_dir = cfg.results_dir / cfg.ticker.replace("/", "_") / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    for name in ("backtest_report.md", "backtest_report.json", "backtest_days.csv"):
        src = out / name
        if src.exists():
            (latest_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    return out


def write_batch_reports(batch: "BatchRunResult", output_dir: Optional[Path] = None) -> Path:
    """Write aggregate batch report across tickers. Returns output directory."""
    from backtest.batch import BATCH_HOME, BatchRunResult  # noqa: F811

    out = output_dir or (
        BATCH_HOME / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=True)

    all_days: List[BacktestDayResult] = []
    per_ticker: dict = {}

    for run in batch.runs:
        stats = _accuracy_stats(run.day_results)
        per_ticker[run.config.ticker] = {
            "days": batch.ticker_days.get(run.config.ticker, run.trading_days),
            "accuracy": stats,
            "total_return_pct": run.total_return_pct,
            "starting_equity": run.starting_equity,
            "ending_equity": run.ending_equity,
            "max_drawdown_pct": _max_drawdown(run.equity_curve),
            "closed_trades": len(run.closed_trades),
        }
        all_days.extend(run.day_results)

    overall = _accuracy_stats(all_days)

    payload = {
        "tickers": batch.tickers,
        "sample_count": batch.sample_count,
        "pool_days": batch.pool_days,
        "seed": batch.seed,
        "ticker_days": batch.ticker_days,
        "overall_accuracy": overall,
        "per_ticker": per_ticker,
        "runs": [
            {
                "ticker": r.config.ticker,
                "trading_days": r.trading_days,
                "total_return_pct": r.total_return_pct,
                "accuracy": _accuracy_stats(r.day_results),
            }
            for r in batch.runs
        ],
    }

    json_path = out / "batch_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out / "batch_days.csv"
    if all_days:
        fieldnames = ["ticker"] + list(all_days[0].to_dict().keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for run in batch.runs:
                for row in run.day_results:
                    d = row.to_dict()
                    d["ticker"] = run.config.ticker
                    writer.writerow(d)

    md_lines = [
        "# Batch Backtest Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Sampling",
        "",
        f"- Tickers: **{len(batch.tickers)}** ({', '.join(batch.tickers)})",
        f"- Random days per ticker: **{batch.sample_count}**",
        f"- Sample pool: **{batch.pool_days}** trading days",
        f"- Seed: **{batch.seed}**",
        "",
        "## Overall Accuracy",
        "",
    ]

    if overall["accuracy_pct"] is not None:
        md_lines.append(
            f"- **{overall['correct']}/{overall['scored']}** correct "
            f"({overall['accuracy_pct']:.1f}%) across all tickers"
        )
        md_lines.append(
            f"- {overall['total_days']} total days | "
            f"{overall['held_days']} held (not scored)"
        )
    else:
        md_lines.append("- No scored long/short signals yet")

    md_lines.extend([
        "",
        "## Per-Ticker Summary",
        "",
        "| Ticker | Days | Scored | Correct | Accuracy | Return |",
        "|--------|------|--------|---------|----------|--------|",
    ])

    for ticker in batch.tickers:
        info = per_ticker.get(ticker, {})
        acc = info.get("accuracy", {})
        scored = acc.get("scored", 0)
        correct = acc.get("correct", 0)
        pct = acc.get("accuracy_pct")
        acc_str = f"{correct}/{scored} ({pct:.1f}%)" if pct is not None else "—"
        ret = info.get("total_return_pct", 0.0)
        day_list = batch.ticker_days.get(ticker, [])
        md_lines.append(
            f"| {ticker} | {len(day_list)} | {scored} | {correct} | {acc_str} | {ret:+.2f}% |"
        )

    md_lines.extend([
        "",
        "## Sampled Days",
        "",
    ])
    for ticker in batch.tickers:
        days = batch.ticker_days.get(ticker, [])
        md_lines.append(f"- **{ticker}**: {', '.join(days)}")

    md_lines.extend([
        "",
        "Per-ticker reports: `backtest/results/<TICKER>/latest/backtest_report.md`",
        "",
    ])

    md_path = out / "batch_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    latest_dir = BATCH_HOME / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    for name in ("batch_report.md", "batch_report.json", "batch_days.csv"):
        src = out / name
        if src.exists():
            (latest_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    return out
