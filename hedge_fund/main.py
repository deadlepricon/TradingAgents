"""Hedge Fund Manager — CLI entry point.

All core logic lives in ``HedgeFundSession``.  This module is a thin CLI
wrapper that parses arguments, creates a session, and delegates.

Usage
-----
    # Start the scheduler loop (blocks)
    #   crypto-only watchlist → 24/7, every hour
    #   stocks / mixed        → 6 AM–5 PM America/Los_Angeles, Mon–Fri
    python -m hedge_fund.main

    # Single immediate cycle — great for testing
    python -m hedge_fund.main --run-now

    # Watchlist management
    python -m hedge_fund.main --add TSLA
    python -m hedge_fund.main --remove ETH-USD
    python -m hedge_fund.main --show-watchlist

    # Inspect portfolio and last cycle
    python -m hedge_fund.main --show-portfolio
    python -m hedge_fund.main --status
"""

import argparse
import json
import logging

# ── Logging: all output goes to the log file, nothing to the terminal ─────────
# Must happen before any hedge_fund imports so every module-level logger picks
# up the file handler from the start.
from pathlib import Path as _Path
_LOG_DIR = _Path.home() / ".tradingagents" / "hedge_fund"
_LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    filename=str(_LOG_DIR / "hedge_fund.log"),
    filemode="a",
    force=True,  # override any previously-set handlers
)

# Silence noisy third-party loggers that would otherwise bury hedge-fund events
# with hundreds of raw HTTP-request lines per cycle.
for _noisy in (
    "httpx", "httpcore",
    "openai", "openai._base_client",
    "anthropic", "anthropic._base_client",
    "langchain", "langchain_core", "langchain_openai", "langchain_anthropic",
    "langgraph",
):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
# ──────────────────────────────────────────────────────────────────────────────

from hedge_fund.session import HedgeFundSession


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Hedge Fund Manager — automated paper trading on top of TradingAgents. "
            "Runs hourly from 6 AM to 3 PM PST on weekdays by default."
        )
    )
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="Execute one analysis cycle immediately and exit (no scheduling).",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable the Rich live display and fall back to plain logging.",
    )
    parser.add_argument(
        "--add",
        metavar="TICKER",
        help="Add TICKER to the watchlist and exit.",
    )
    parser.add_argument(
        "--remove",
        metavar="TICKER",
        help="Remove TICKER from the watchlist and exit.",
    )
    parser.add_argument(
        "--show-watchlist",
        action="store_true",
        help="Print the current watchlist and exit.",
    )
    parser.add_argument(
        "--show-portfolio",
        action="store_true",
        help="Print the current portfolio snapshot as JSON and exit.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print the current portfolio + last cycle result as JSON and exit.",
    )
    parser.add_argument(
        "--add-position",
        metavar="TICKER",
        help=(
            "Inject a paper position for TICKER and exit. "
            "Use --avg-cost and --pct to customise (defaults: current price, 25%%)."
        ),
    )
    parser.add_argument(
        "--avg-cost",
        metavar="PRICE",
        type=float,
        default=None,
        help="Average cost per share/coin for --add-position (default: current market price).",
    )
    parser.add_argument(
        "--pct",
        metavar="PCT",
        type=float,
        default=25.0,
        help="Portfolio %% to allocate for --add-position (default: 25).",
    )
    parser.add_argument(
        "--reset-portfolio",
        action="store_true",
        help="Wipe the paper portfolio back to $100,000 cash and exit.",
    )
    args = parser.parse_args()

    # Read-only commands — no LLM client needed
    if args.add or args.remove or args.show_watchlist:
        from hedge_fund.watchlist import Watchlist

        wl = Watchlist()
        if args.add:
            added = wl.add(args.add.upper())
            print(
                f"{args.add.upper()} {'added' if added else 'already present'}. "
                f"Watchlist: {wl.list()}"
            )
        if args.remove:
            removed = wl.remove(args.remove.upper())
            print(
                f"{args.remove.upper()} {'removed' if removed else 'not found'}. "
                f"Watchlist: {wl.list()}"
            )
        if args.show_watchlist:
            print("Watchlist:", wl.list())
        return

    if args.reset_portfolio:
        from hedge_fund.config import PORTFOLIO_PATH, TRADES_PATH

        for p in (PORTFOLIO_PATH, TRADES_PATH):
            if p.exists():
                p.unlink()
                print(f"Deleted {p}")
        print("Portfolio reset to $100,000 cash.")
        return

    if args.add_position:
        from hedge_fund.portfolio import Portfolio
        from hedge_fund.trade_rules import build_position_plan

        ticker = args.add_position.upper()
        port = Portfolio()

        # Resolve price
        cost = args.avg_cost
        if cost is None:
            cost = port.get_price(ticker)
            if cost is None:
                print(f"Could not fetch price for {ticker}. Use --avg-cost PRICE.")
                return
            print(f"Using current market price: ${cost:,.2f}")

        alloc_dollars = port.total_value() * (args.pct / 100.0)
        shares = alloc_dollars / cost
        plan = build_position_plan(
            ticker=ticker,
            side="long",
            entry_price=cost,
            entry_reason=(
                f"Manual injection at ${cost:,.2f} ({args.pct:.0f}% of portfolio)"
            ),
        )
        ok = port.buy(ticker, shares, cost, plan=plan)
        if ok:
            snap = port.snapshot(prices={ticker: cost})
            pos = snap["positions"][ticker]
            print(
                f"Injected position: {ticker}\n"
                f"  Shares:      {pos['shares']:.6f}\n"
                f"  Avg cost:    ${pos['avg_cost']:,.2f}\n"
                f"  Value:       ${pos.get('market_value', alloc_dollars):,.2f} ({args.pct:.0f}% of portfolio)\n"
                f"  Cash left:   ${snap['cash']:,.2f}\n"
                f"  Total value: ${snap['total_value']:,.2f}"
            )
        else:
            print(f"Injection failed — insufficient cash.")
        return

    if args.show_portfolio:
        from hedge_fund.portfolio import Portfolio

        snap = Portfolio().snapshot()
        print(json.dumps(snap, indent=2, default=str))
        return

    if args.status:
        from hedge_fund.portfolio import Portfolio
        from hedge_fund.watchlist import Watchlist
        from hedge_fund.session import load_last_cycle

        status = {
            "portfolio": Portfolio().snapshot(),
            "watchlist": Watchlist().list(),
            "last_cycle": load_last_cycle(),
        }
        print(json.dumps(status, indent=2, default=str))
        return

    # Commands below need a full session (LLM client initialised here)
    log_path = _LOG_DIR / "hedge_fund.log"
    print(f"Logs → {log_path}")
    session = HedgeFundSession()
    show_ui = not args.no_ui
    session.start(run_once=args.run_now, show_ui=show_ui)


if __name__ == "__main__":
    main()
