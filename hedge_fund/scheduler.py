"""Scheduler: fast monitor ticks + trigger-driven full cycles within market hours.

Day-trading cadence
-------------------
* Every ``MONITOR_INTERVAL_MINUTES`` (default 5) the monitor checks prices,
  volume, and open-position P&L with no LLM calls.
* When a trigger fires, a full analysis cycle runs for the triggered tickers
  only.
* Every ``CYCLE_INTERVAL_MINUTES`` (default 60) a baseline full-watchlist
  cycle runs regardless of triggers, as a safety net.

Shutdown behaviour
------------------
* First  Ctrl+C  — graceful: finish the current cycle, then exit cleanly.
* Second Ctrl+C  — immediate: force-exit right now (saves portfolio first).
* SIGTERM        — same as first Ctrl+C (graceful).
"""

import logging
import signal
import sys
import time
from datetime import datetime, timedelta
from typing import Callable, List, Optional
from zoneinfo import ZoneInfo

from hedge_fund.config import (
    CYCLE_INTERVAL_MINUTES,
    MARKET_CLOSE_HOUR,
    MARKET_OPEN_HOUR,
    MONITOR_INTERVAL_MINUTES,
    POSITION_REVIEW_INTERVAL_MINUTES,
)

logger = logging.getLogger(__name__)

TZ = ZoneInfo("America/Los_Angeles")

_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-USDC", "-BTC", "-ETH", "-EUR", "-GBP")

_shutdown_requested = False
_force_exit_on_next_signal = False


def _handle_signal(signum: int, frame) -> None:  # noqa: ANN001
    global _shutdown_requested, _force_exit_on_next_signal

    if _force_exit_on_next_signal:
        # Second Ctrl+C — get out immediately
        logger.warning("Forced exit requested — terminating now.")
        sys.exit(1)

    _shutdown_requested = True
    _force_exit_on_next_signal = True
    logger.info(
        "Ctrl+C received — will stop after this cycle completes.\n"
        "Press Ctrl+C again to force-quit immediately."
    )


def now_local() -> datetime:
    """Return the current time in America/Los_Angeles (handles PST / PDT)."""
    return datetime.now(TZ)


def is_crypto_ticker(ticker: str) -> bool:
    """Return True when *ticker* uses a crypto pair suffix (e.g. ``BTC-USD``)."""
    upper = ticker.strip().upper()
    return any(upper.endswith(suffix) for suffix in _CRYPTO_SUFFIXES)


def is_crypto_only_watchlist(tickers: list[str]) -> bool:
    """Return True when every watchlist ticker is crypto (24/7 scheduling applies)."""
    if not tickers:
        return False
    return all(is_crypto_ticker(ticker) for ticker in tickers)


def _next_interval_boundary(
    now: datetime, interval_minutes: int = CYCLE_INTERVAL_MINUTES
) -> datetime:
    """Snap forward from *now* to the next interval boundary."""
    elapsed_minutes = now.minute + now.second / 60 + now.microsecond / 60_000_000
    slots_done = int(elapsed_minutes // interval_minutes)
    next_slot = now.replace(second=0, microsecond=0).replace(
        minute=(slots_done + 1) * interval_minutes % 60
    )
    if (slots_done + 1) * interval_minutes >= 60:
        next_slot = next_slot.replace(minute=0) + timedelta(
            hours=(slots_done + 1) * interval_minutes // 60
        )
    return next_slot


def is_market_open(
    dt: Optional[datetime] = None,
    *,
    crypto_24_7: bool = False,
) -> bool:
    """Return True if *dt* falls within the trading window on a weekday.

    When ``crypto_24_7`` is True (crypto-only watchlist), the window is always
    open — crypto markets trade around the clock.

    Saturday = weekday 5, Sunday = 6.
    """
    if crypto_24_7:
        return True
    dt = dt or now_local()
    if dt.weekday() >= 5:
        return False
    return MARKET_OPEN_HOUR <= dt.hour < MARKET_CLOSE_HOUR


def _next_slot_in_window(
    interval_minutes: int, *, crypto_24_7: bool = False
) -> datetime:
    """Return the next *interval_minutes* slot that falls inside market hours.

    Snaps forward to the nearest N-minute boundary, then walks ahead until it
    lands inside the trading window.  Walks forward at most 7 days; raises
    ``RuntimeError`` if no slot is found (misconfigured window).

    Crypto-only watchlists skip the weekday/hour window and schedule every
    *interval_minutes* around the clock.
    """
    now = now_local()
    interval = timedelta(minutes=interval_minutes)

    next_slot = _next_interval_boundary(now, interval_minutes)
    if crypto_24_7:
        return next_slot

    # Walk forward until the slot is inside market hours
    max_slots = int(7 * 24 * 60 / interval_minutes)
    for _ in range(max_slots):
        if is_market_open(next_slot):
            return next_slot
        # Jump to the open of the next trading day if we're outside the window
        if next_slot.weekday() >= 5 or next_slot.hour >= MARKET_CLOSE_HOUR:
            next_day = (next_slot + timedelta(days=1)).replace(
                hour=MARKET_OPEN_HOUR, minute=0, second=0, microsecond=0
            )
            # Skip to Monday if it's a weekend
            while next_day.weekday() >= 5:
                next_day += timedelta(days=1)
            next_slot = next_day
        elif next_slot.hour < MARKET_OPEN_HOUR:
            next_slot = next_slot.replace(
                hour=MARKET_OPEN_HOUR, minute=0, second=0, microsecond=0
            )
        else:
            next_slot += interval

    raise RuntimeError("Could not find a market-open slot within 7 days.")


def next_cycle_time(*, crypto_24_7: bool = False) -> datetime:
    """Next baseline full-cycle slot (every CYCLE_INTERVAL_MINUTES) in market hours."""
    return _next_slot_in_window(CYCLE_INTERVAL_MINUTES, crypto_24_7=crypto_24_7)


def next_monitor_time(*, crypto_24_7: bool = False) -> datetime:
    """Next monitor tick (every MONITOR_INTERVAL_MINUTES) in market hours."""
    return _next_slot_in_window(MONITOR_INTERVAL_MINUTES, crypto_24_7=crypto_24_7)


def is_baseline_due(
    last_baseline: Optional[datetime], now: Optional[datetime] = None
) -> bool:
    """True when a baseline full-watchlist cycle should run.

    A baseline cycle is due when one has never run, or when at least
    ``CYCLE_INTERVAL_MINUTES`` have elapsed since the last one.
    """
    if last_baseline is None:
        return True
    now = now or now_local()
    return now - last_baseline >= timedelta(minutes=CYCLE_INTERVAL_MINUTES)


def is_position_review_due(
    last_review: Optional[datetime], now: Optional[datetime] = None
) -> bool:
    """True when the cheap open-position review should run.

    Runs between baselines so an invalidation condition that fires mid-session
    is acted on within the hour instead of waiting for the next full cycle.
    Returns False when the interval is configured to 0 (disabled).
    """
    if not POSITION_REVIEW_INTERVAL_MINUTES:
        return False
    if last_review is None:
        return True
    now = now or now_local()
    return now - last_review >= timedelta(minutes=POSITION_REVIEW_INTERVAL_MINUTES)


def _sleep_until(target: datetime) -> None:
    """Sleep in 5-second slices until *target*, honouring shutdown requests."""
    while not _shutdown_requested:
        remaining = (target - now_local()).total_seconds()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 5))


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------


def is_shutdown_requested() -> bool:
    """Return True after the first Ctrl+C (graceful-stop flag is set)."""
    return _shutdown_requested


def reset() -> None:
    """Reset shutdown state — call before starting a new run."""
    global _shutdown_requested, _force_exit_on_next_signal
    _shutdown_requested = False
    _force_exit_on_next_signal = False


def setup_signals() -> None:
    """Register SIGINT / SIGTERM handlers."""
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------


def run_scheduler(
    cycle_fn: Callable[..., None],
    run_once: bool = False,
    *,
    crypto_24_7: bool = False,
    monitor_fn: Optional[Callable[[], List]] = None,
) -> None:
    """Start the main scheduler loop.

    Args:
        cycle_fn: Callable executing one full analysis cycle. Called with no
            arguments for baseline full-watchlist cycles, or with
            ``tickers=[...]`` and ``trigger_context={ticker: reason}`` for
            trigger-driven cycles scoped to a watchlist subset.
        run_once: When True, execute one cycle immediately and return (useful for
            ``--run-now`` testing).
        crypto_24_7: When True, run every interval with no weekday/hour window
            (crypto-only watchlists).
        monitor_fn: Optional zero-argument callable returning a list of
            ``hedge_fund.monitor.Trigger``. When provided, the loop ticks every
            ``MONITOR_INTERVAL_MINUTES`` and runs trigger-driven cycles between
            hourly baselines. When None, the legacy hourly-only behaviour applies.
    """
    global _shutdown_requested, _force_exit_on_next_signal
    _shutdown_requested = False
    _force_exit_on_next_signal = False

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if run_once:
        logger.info("--run-now: executing a single immediate cycle.")
        try:
            cycle_fn()
        except KeyboardInterrupt:
            logger.warning("Interrupted during --run-now cycle.")
        return

    if crypto_24_7:
        logger.info(
            "Hedge Fund Manager started — crypto watchlist, running 24/7 "
            "(monitor every %d min, baseline cycle every %d min)  |  "
            "Ctrl+C once = graceful stop, twice = force quit",
            MONITOR_INTERVAL_MINUTES,
            CYCLE_INTERVAL_MINUTES,
        )
    else:
        logger.info(
            "Hedge Fund Manager started — trading window %02d:00–%02d:00 "
            "America/Los_Angeles (Mon–Fri), monitor every %d min  |  "
            "Ctrl+C once = graceful stop, twice = force quit",
            MARKET_OPEN_HOUR,
            MARKET_CLOSE_HOUR,
            MONITOR_INTERVAL_MINUTES,
        )

    last_baseline: Optional[datetime] = None

    def _run_cycle(**kwargs) -> bool:
        """Run cycle_fn, returning False when the loop should stop."""
        try:
            cycle_fn(**kwargs)
        except KeyboardInterrupt:
            return False
        except Exception as exc:
            logger.error("Cycle raised an unhandled error: %s", exc, exc_info=True)
        return not _shutdown_requested

    while not _shutdown_requested:
        now = now_local()

        if not is_market_open(now, crypto_24_7=crypto_24_7):
            next_run = next_cycle_time(crypto_24_7=crypto_24_7)
            logger.info(
                "Market is closed. Next open: %s (in %.0f min).",
                next_run.strftime("%Y-%m-%d %H:%M %Z"),
                (next_run - now).total_seconds() / 60,
            )
            _sleep_until(next_run)
            continue

        if monitor_fn is None or is_baseline_due(last_baseline, now):
            logger.info(
                "=== Baseline cycle starting at %s ===",
                now.strftime("%Y-%m-%d %H:%M:%S %Z"),
            )
            if not _run_cycle():
                break
            last_baseline = now
        else:
            try:
                triggers = monitor_fn() or []
            except Exception as exc:
                logger.error("Monitor check failed: %s", exc, exc_info=True)
                triggers = []

            if triggers:
                tickers = [t.ticker for t in triggers]
                context = {t.ticker: t.reason for t in triggers}
                logger.info(
                    "=== Trigger cycle starting at %s — %s ===",
                    now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                    ", ".join(f"{t.ticker} ({t.reason})" for t in triggers),
                )
                if not _run_cycle(tickers=tickers, trigger_context=context):
                    break

        if _shutdown_requested:
            break

        if monitor_fn is None:
            next_run = next_cycle_time(crypto_24_7=crypto_24_7)
        else:
            next_run = next_monitor_time(crypto_24_7=crypto_24_7)
        logger.info(
            "Next tick at %s (in %.0f min).",
            next_run.strftime("%H:%M %Z"),
            (next_run - now_local()).total_seconds() / 60,
        )
        _sleep_until(next_run)

    logger.info("Hedge Fund Manager shut down cleanly.")
