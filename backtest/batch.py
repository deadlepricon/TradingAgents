"""Multi-ticker batch backtests with random day sampling."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from backtest.config import BATCH_HOME, DEFAULT_SAMPLE_TICKERS, BacktestConfig
from backtest.report import write_batch_reports, write_reports
from backtest.runner import BacktestRunResult, BacktestRunner
from backtest.scoring import sample_trading_days

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"


@dataclass
class BatchRunResult:
    """Aggregate result across multiple tickers."""

    tickers: List[str]
    sample_count: int
    pool_days: int
    seed: Optional[int]
    ticker_days: Dict[str, List[str]]
    runs: List[BacktestRunResult] = field(default_factory=list)


def manifest_path() -> Path:
    return BATCH_HOME / MANIFEST_NAME


def load_manifest(path: Optional[Path] = None) -> Optional[dict]:
    p = path or manifest_path()
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_manifest(
    ticker_days: Dict[str, List[str]],
    *,
    tickers: List[str],
    sample_count: int,
    pool_days: int,
    seed: Optional[int],
    path: Optional[Path] = None,
) -> Path:
    p = path or manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "sample_count": sample_count,
        "pool_days": pool_days,
        "seed": seed,
        "ticker_days": ticker_days,
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def resolve_ticker_days(
    tickers: List[str],
    sample_count: int,
    pool_days: int,
    holding_days: int,
    seed: Optional[int],
    resume: bool,
) -> Dict[str, List[str]]:
    """Build or reload the per-ticker random day map."""
    if resume:
        manifest = load_manifest()
        if manifest and manifest.get("ticker_days"):
            saved = manifest["ticker_days"]
            missing = [t for t in tickers if t not in saved]
            if not missing:
                logger.info("Loaded batch manifest from %s", manifest_path())
                return {t: saved[t] for t in tickers}
            logger.warning(
                "Manifest missing tickers %s — re-sampling those only", missing
            )
            ticker_days = {t: saved[t] for t in tickers if t in saved}
        else:
            ticker_days = {}
    else:
        ticker_days = {}

    for ticker in tickers:
        if ticker in ticker_days:
            continue
        days = sample_trading_days(
            ticker,
            n=sample_count,
            pool_days=pool_days,
            holding_days=holding_days,
            seed=seed,
        )
        ticker_days[ticker] = days
        logger.info(
            "Sampled %d days for %s: %s",
            sample_count,
            ticker,
            ", ".join(days),
        )

    save_manifest(
        ticker_days,
        tickers=tickers,
        sample_count=sample_count,
        pool_days=pool_days,
        seed=seed,
    )
    return ticker_days


def run_batch(
    base_config: BacktestConfig,
    tickers: Optional[List[str]] = None,
    sample_count: int = 5,
    pool_days: Optional[int] = None,
    seed: Optional[int] = None,
) -> BatchRunResult:
    """Run random-day backtests across multiple tickers."""
    universe = tickers or DEFAULT_SAMPLE_TICKERS
    pool = pool_days if pool_days is not None else base_config.sample_pool_days
    rng_seed = seed if seed is not None else base_config.random_seed

    ticker_days = resolve_ticker_days(
        universe,
        sample_count=sample_count,
        pool_days=pool,
        holding_days=base_config.holding_days,
        seed=rng_seed,
        resume=base_config.resume,
    )

    batch = BatchRunResult(
        tickers=universe,
        sample_count=sample_count,
        pool_days=pool,
        seed=rng_seed,
        ticker_days=ticker_days,
    )

    for ticker in universe:
        logger.info("=== Batch: %s (%d days) ===", ticker, len(ticker_days[ticker]))
        cfg = BacktestConfig(
            ticker=ticker,
            n_days=sample_count,
            holding_days=base_config.holding_days,
            leverage=base_config.leverage,
            position_pct=base_config.position_pct,
            starting_capital=base_config.starting_capital,
            model=base_config.model,
            analysts=list(base_config.analysts),
            hold_threshold=base_config.hold_threshold,
            end_buffer_days=base_config.end_buffer_days,
            results_dir=base_config.results_dir,
            resume=base_config.resume,
            dry_run=base_config.dry_run,
            report_only=base_config.report_only,
            run_days=ticker_days[ticker],
            sample_pool_days=pool,
            random_seed=rng_seed,
            concise_outputs=base_config.concise_outputs,
        )
        runner = BacktestRunner(cfg)
        run_result = runner.run()
        write_reports(run_result)
        batch.runs.append(run_result)

    write_batch_reports(batch)
    return batch
