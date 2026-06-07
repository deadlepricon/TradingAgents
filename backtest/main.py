"""CLI entry point for walk-forward backtesting."""

from __future__ import annotations

import argparse
import logging
import sys

from backtest.batch import run_batch
from backtest.config import BATCH_HOME, DEFAULT_SAMPLE_TICKERS, BacktestConfig
from backtest.report import write_reports
from backtest.runner import BacktestRunner
from backtest.scoring import HOLD_RATINGS, sample_trading_days


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward backtest for TradingAgents predictions",
    )
    parser.add_argument("--ticker", default="BTC-USD", help="Ticker symbol")
    parser.add_argument("--days", type=int, default=50, help="Number of trading days")
    parser.add_argument(
        "--holding-days",
        type=int,
        default=5,
        help="Hold period in trading days",
    )
    parser.add_argument("--leverage", type=float, default=5.0, help="Leverage multiplier")
    parser.add_argument(
        "--position-pct",
        type=float,
        default=0.10,
        help="Margin fraction of equity per trade",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="DeepSeek model (default: deepseek-v4-flash)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip days that already have cached results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Price/scoring only — no LLM agent calls",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild report from cached day results only (no LLM calls)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run multiple tickers with random day sampling (see --sample)",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help=f"Comma-separated tickers for --batch (default: {len(DEFAULT_SAMPLE_TICKERS)}-ticker mix)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Pick N random trading days per ticker (implies --batch unless --ticker is set alone)",
    )
    parser.add_argument(
        "--pool-days",
        type=int,
        default=120,
        help="Trading-day pool size for random sampling (default: 120)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for day sampling (default: 42)",
    )
    parser.add_argument(
        "--no-concise",
        action="store_true",
        help="Use full-length agent reports (default: 2-paragraph cap for backtests)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from hedge_fund.config import QUIET_THINK_LLM

    tickers = None
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    use_batch = args.batch
    sample_count = args.sample

    config = BacktestConfig(
        ticker=args.ticker.upper(),
        n_days=args.days,
        holding_days=args.holding_days,
        leverage=args.leverage,
        position_pct=args.position_pct,
        model=args.model or QUIET_THINK_LLM,
        resume=args.resume,
        dry_run=args.dry_run,
        report_only=args.report_only,
        sample_pool_days=args.pool_days,
        random_seed=args.seed,
        concise_outputs=not args.no_concise,
    )

    if config.report_only:
        logging.info("Report-only mode — using cached day results")
    elif config.dry_run:
        logging.info("Dry-run mode — skipping LLM calls")

    if use_batch:
        universe = tickers or DEFAULT_SAMPLE_TICKERS
        n = sample_count or 5
        batch = run_batch(
            config,
            tickers=universe,
            sample_count=n,
            pool_days=args.pool_days,
            seed=args.seed,
        )
        latest = BATCH_HOME / "latest" / "batch_report.md"
        all_scored = sum(
            1
            for run in batch.runs
            for r in run.day_results
            if r.rating not in HOLD_RATINGS and r.correct is not None
        )
        all_correct = sum(
            1
            for run in batch.runs
            for r in run.day_results
            if r.correct is True
        )
        print(f"\nBatch backtest complete ({len(universe)} tickers × {n} days)")
        if all_scored:
            print(
                f"  Overall signal accuracy: {all_correct}/{all_scored} "
                f"({100 * all_correct / all_scored:.1f}%)"
            )
        print(f"  Batch report: {latest}")
        print(f"  Manifest: {BATCH_HOME / 'manifest.json'}")
        return 0

    if sample_count is not None:
        run_days = sample_trading_days(
            config.ticker,
            n=sample_count,
            pool_days=args.pool_days,
            holding_days=config.holding_days,
            seed=args.seed,
        )
        config = BacktestConfig(
            ticker=config.ticker,
            n_days=sample_count,
            holding_days=config.holding_days,
            leverage=config.leverage,
            position_pct=config.position_pct,
            starting_capital=config.starting_capital,
            model=config.model,
            analysts=list(config.analysts),
            resume=config.resume,
            dry_run=config.dry_run,
            report_only=config.report_only,
            run_days=run_days,
            sample_pool_days=args.pool_days,
            random_seed=args.seed,
        )
        logging.info(
            "Random sample for %s (%d days): %s",
            config.ticker,
            sample_count,
            ", ".join(run_days),
        )

    runner = BacktestRunner(config)
    run_result = runner.run()
    out_dir = write_reports(run_result)
    latest = config.results_dir / config.ticker.replace("/", "_") / "latest"

    scored = sum(
        1 for r in run_result.day_results
        if r.rating not in HOLD_RATINGS and r.correct is not None
    )
    correct = sum(1 for r in run_result.day_results if r.correct is True)

    print(f"\nBacktest complete for {config.ticker}")
    print(f"  Days in report: {len(run_result.day_results)}")
    if scored:
        print(f"  Signal accuracy: {correct}/{scored} ({100 * correct / scored:.1f}%)")
    print(f"  Return: {run_result.total_return_pct:+.2f}%")
    print(f"  Latest report: {latest / 'backtest_report.md'}")
    print(f"  Day logs: {latest.parent / 'day_logs'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
