"""Scheduler: runs the hedge fund cycle every hour within the 6 AM–5 PM PST window.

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
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from hedge_fund.config import CYCLE_INTERVAL_MINUTES, MARKET_CLOSE_HOUR, MARKET_OPEN_HOUR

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


def _next_interval_boundary(now: datetime) -> datetime:
    """Snap forward from *now* to the next cycle interval boundary."""
    interval = timedelta(minutes=CYCLE_INTERVAL_MINUTES)
    elapsed_minutes = now.minute + now.second / 60 + now.microsecond / 60_000_000
    slots_done = int(elapsed_minutes // CYCLE_INTERVAL_MINUTES)
    next_slot = now.replace(second=0, microsecond=0).replace(
        minute=(slots_done + 1) * CYCLE_INTERVAL_MINUTES % 60
    )
    if (slots_done + 1) * CYCLE_INTERVAL_MINUTES >= 60:
        next_slot = next_slot.replace(minute=0) + timedelta(
            hours=(slots_done + 1) * CYCLE_INTERVAL_MINUTES // 60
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


def next_cycle_time(*, crypto_24_7: bool = False) -> datetime:
    """Return the next CYCLE_INTERVAL_MINUTES slot that falls inside market hours.

    Snaps forward to the nearest N-minute boundary, then walks ahead until it
    lands inside the trading window.  Walks forward at most 7 days; raises
    ``RuntimeError`` if no slot is found (misconfigured window).

    Crypto-only watchlists skip the weekday/hour window and schedule every
    ``CYCLE_INTERVAL_MINUTES`` around the clock.
    """
    now = now_local()
    interval = timedelta(minutes=CYCLE_INTERVAL_MINUTES)

    next_slot = _next_interval_boundary(now)
    if crypto_24_7:
        return next_slot

    # Walk forward until the slot is inside market hours
    max_slots = int(7 * 24 * 60 / CYCLE_INTERVAL_MINUTES)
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
    cycle_fn: Callable[[], None],
    run_once: bool = False,
    *,
    crypto_24_7: bool = False,
) -> None:
    """Start the main scheduler loop.

    Args:
        cycle_fn: Zero-argument callable executed each hour during market hours.
        run_once: When True, execute one cycle immediately and return (useful for
            ``--run-now`` testing).
        crypto_24_7: When True, run every interval with no weekday/hour window
            (crypto-only watchlists).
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
            "(every %d min)  |  Ctrl+C once = graceful stop, twice = force quit",
            CYCLE_INTERVAL_MINUTES,
        )
    else:
        logger.info(
            "Hedge Fund Manager started — trading window %02d:00–%02d:00 "
            "America/Los_Angeles (Mon–Fri)  |  Ctrl+C once = graceful stop, twice = force quit",
            MARKET_OPEN_HOUR,
            MARKET_CLOSE_HOUR,
        )

    while not _shutdown_requested:
        now = now_local()

        if is_market_open(now, crypto_24_7=crypto_24_7):
            logger.info(
                "=== Cycle starting at %s ===",
                now.strftime("%Y-%m-%d %H:%M:%S %Z"),
            )
            try:
                cycle_fn()
            except KeyboardInterrupt:
                # Raised if sys.exit(1) propagates up — already logged above
                break
            except Exception as exc:
                logger.error("Cycle raised an unhandled error: %s", exc, exc_info=True)

            if _shutdown_requested:
                break

            next_run = next_cycle_time(crypto_24_7=crypto_24_7)
            wait_min = (next_run - now_local()).total_seconds() / 60
            logger.info(
                "Cycle complete. Next cycle at %s (in %.0f min).",
                next_run.strftime("%H:%M %Z"),
                wait_min,
            )
            _sleep_until(next_run)
        else:
            next_run = next_cycle_time(crypto_24_7=crypto_24_7)
            wait_min = (next_run - now).total_seconds() / 60
            logger.info(
                "Market is closed. Next open: %s (in %.0f min).",
                next_run.strftime("%Y-%m-%d %H:%M %Z"),
                wait_min,
            )
            _sleep_until(next_run)

    logger.info("Hedge Fund Manager shut down cleanly.")
