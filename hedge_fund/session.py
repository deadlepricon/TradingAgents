"""HedgeFundSession — the primary programmatic interface to the Hedge Fund Manager.

External code (scripts, notebooks, other agents, orchestrators) should talk to
the hedge fund through this class rather than calling individual modules:

    from hedge_fund import HedgeFundSession

    session = HedgeFundSession()
    result = session.run_cycle()          # returns a CycleResult

    # Or supply runtime overrides:
    session = HedgeFundSession(
        config={"llm_provider": "anthropic", "deep_think_llm": "claude-opus-4"},
        tickers=["NVDA", "AAPL"],
        starting_capital=50_000,
    )
    result = session.run_cycle(trade_date="2026-06-04")
    print(result.summary())
"""

import json
import logging
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

from hedge_fund.config import (
    CYCLES_PATH,
    TRADINGAGENTS_CONFIG_OVERRIDES,
)
from hedge_fund.manager import HedgeFundManager, ManagerDecision, Order
from hedge_fund.portfolio import Portfolio
from hedge_fund.scheduler import is_crypto_only_watchlist, run_scheduler
from hedge_fund.watchlist import Watchlist

if TYPE_CHECKING:
    from hedge_fund.display import HedgeFundDisplay

logger = logging.getLogger(__name__)

_CRYPTO_SUFFIXES = ("-USD", "-BTC", "-ETH", "-USDT", "-EUR", "-GBP")


def load_last_cycle() -> Optional[dict]:
    """Read the most recent cycle result from ``cycles.jsonl`` without a session.

    Returns ``None`` if no cycles have been recorded yet.
    """
    if not CYCLES_PATH.exists():
        return None
    try:
        lines = CYCLES_PATH.read_text(encoding="utf-8").splitlines()
        for line in reversed(lines):
            line = line.strip()
            if line:
                return json.loads(line)
    except Exception as exc:
        logger.warning("Could not read cycles log: %s", exc)
    return None


def _extract_text(content: Any) -> Optional[str]:
    """Extract plain text from a LangChain message content field."""
    if not content:
        return None
    if isinstance(content, str):
        return content.strip() or None
    if isinstance(content, dict):
        t = content.get("text", "")
        return t.strip() or None
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", "").strip())
            elif isinstance(item, str):
                parts.append(item.strip())
        result = " ".join(p for p in parts if p)
        return result or None
    return str(content).strip() or None


def _detect_asset_type(ticker: str) -> str:
    return (
        "crypto"
        if any(ticker.upper().endswith(s) for s in _CRYPTO_SUFFIXES)
        else "stock"
    )


# ------------------------------------------------------------------
# CycleResult — structured output of a single analysis cycle
# ------------------------------------------------------------------


@dataclass
class SignalResult:
    """TradingAgents output for one ticker.

    ``thesis`` is the Portfolio Manager's final decision and carries the
    highest weight.  The other fields surface the underlying analyst work so
    the Hedge Fund Manager can reason over the full picture.
    """

    ticker: str
    rating: str
    thesis: str          # final_trade_decision — PM's full markdown (highest weight)
    asset_type: str
    error: Optional[str] = None

    # ── Rich graph state ──────────────────────────────────────────────
    market_report: str = ""          # technical / market analyst
    sentiment_report: str = ""       # social sentiment analyst
    news_report: str = ""            # news analyst
    fundamentals_report: str = ""    # fundamentals analyst
    investment_plan: str = ""        # research manager's synthesis
    trader_plan: str = ""            # trader's buy/sell/hold proposal


@dataclass
class OrderResult:
    """An order that was attempted this cycle."""

    ticker: str
    action: str
    reasoning: str
    pct_of_portfolio: Optional[float]
    price: Optional[float]
    shares: Optional[float]
    value: Optional[float]
    executed: bool
    error: Optional[str] = None


@dataclass
class CycleResult:
    """Full structured output of one hedge fund cycle.

    Returned by ``HedgeFundSession.run_cycle()``. Can be serialised to a dict
    (``to_dict()``) or summarised as plain text (``summary()``).
    """

    trade_date: str
    started_at: str
    finished_at: str
    elapsed_seconds: float
    signals: List[SignalResult]
    manager_thesis: str
    manager_market_outlook: str
    orders: List[OrderResult]
    portfolio_before: dict
    portfolio_after: dict
    cycle_pnl: float = field(init=False)

    def __post_init__(self) -> None:
        self.cycle_pnl = (
            self.portfolio_after["total_value"] - self.portfolio_before["total_value"]
        )

    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict."""
        d = asdict(self)
        d["cycle_pnl"] = self.cycle_pnl
        return d

    def summary(self) -> str:
        """Return a compact human-readable summary string."""
        executed = [o for o in self.orders if o.executed and o.action != "hold"]
        lines = [
            f"=== Cycle {self.trade_date} ({self.elapsed_seconds:.0f}s) ===",
            f"Market: {self.manager_market_outlook}",
            f"Thesis: {self.manager_thesis}",
            "",
            "Signals:",
        ]
        for s in self.signals:
            err = f"  [ERR: {s.error}]" if s.error else ""
            lines.append(f"  {s.ticker:12s} → {s.rating}{err}")

        lines += ["", "Orders executed:"]
        if executed:
            for o in executed:
                val = f"${o.value:,.2f}" if o.value else "n/a"
                lines.append(
                    f"  {o.action.upper():4s} {o.ticker:12s} {val}  — {o.reasoning}"
                )
        else:
            lines.append("  (no trades this cycle)")

        before = self.portfolio_before["total_value"]
        after = self.portfolio_after["total_value"]
        pnl_sign = "+" if self.cycle_pnl >= 0 else ""
        lines += [
            "",
            f"Portfolio: ${before:,.2f} → ${after:,.2f}  ({pnl_sign}${self.cycle_pnl:,.2f})",
            f"Cash: ${self.portfolio_after['cash']:,.2f}",
            f"Realized P&L (all-time): ${self.portfolio_after['realized_pnl']:+,.2f}",
        ]
        return "\n".join(lines)


# ------------------------------------------------------------------
# HedgeFundSession
# ------------------------------------------------------------------


class HedgeFundSession:
    """Primary interface for running the Hedge Fund Manager.

    All components (portfolio, watchlist, manager LLM, TradingAgentsGraph)
    are initialised once and reused across calls to ``run_cycle()``.

    Args:
        config: Optional dict of overrides applied on top of ``DEFAULT_CONFIG``
            and the built-in ``TRADINGAGENTS_CONFIG_OVERRIDES``.  Any key
            accepted by ``TradingAgentsGraph`` or ``HedgeFundManager`` works here
            (e.g. ``llm_provider``, ``deep_think_llm``, ``temperature``).
        tickers: If supplied, overrides the persisted watchlist for this session
            only (the JSON watchlist file is not modified).
        starting_capital: If the portfolio JSON does not yet exist, this value
            is used as the initial cash balance.  Ignored when a portfolio
            already exists on disk.

    Example::

        from hedge_fund import HedgeFundSession

        session = HedgeFundSession(tickers=["NVDA", "AAPL"])
        result = session.run_cycle()
        print(result.summary())
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        tickers: Optional[List[str]] = None,
        starting_capital: Optional[float] = None,
    ) -> None:
        # Build merged TradingAgents config
        self._ta_config: dict = DEFAULT_CONFIG.copy()
        self._ta_config.update(TRADINGAGENTS_CONFIG_OVERRIDES)
        if config:
            self._ta_config.update(config)

        # Portfolio (optionally with a custom starting balance)
        if starting_capital is not None:
            # Patch the module-level default temporarily for this session's Portfolio
            import hedge_fund.config as _cfg
            _orig = _cfg.STARTING_CAPITAL
            _cfg.STARTING_CAPITAL = starting_capital
            self.portfolio = Portfolio()
            _cfg.STARTING_CAPITAL = _orig
        else:
            self.portfolio = Portfolio()

        # Watchlist — runtime tickers override the persisted list for this session
        self._watchlist_obj = Watchlist()
        self._runtime_tickers: Optional[List[str]] = (
            [t.upper() for t in tickers] if tickers else None
        )

        # Manager LLM agent
        self.manager = HedgeFundManager(config=self._ta_config)

        # Prices from the previous cycle — used by the regime detector
        self._last_prices: Dict[str, float] = {}

        logger.info(
            "HedgeFundSession ready — provider: %s | tickers: %s",
            self._ta_config.get("llm_provider"),
            self.effective_tickers,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def effective_tickers(self) -> List[str]:
        """The tickers that will be analysed this session."""
        return self._runtime_tickers or self._watchlist_obj.list()

    @property
    def crypto_24_7(self) -> bool:
        """True when the watchlist is crypto-only (no weekday/hour trading window)."""
        return is_crypto_only_watchlist(self.effective_tickers)

    @property
    def watchlist(self) -> Watchlist:
        """The underlying persistent watchlist (add / remove tickers here)."""
        return self._watchlist_obj

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def run_cycle(
        self,
        trade_date: Optional[str] = None,
        show_ui: bool = True,
    ) -> CycleResult:
        """Run one full analysis + trading cycle.

        Args:
            trade_date: Date string ``YYYY-MM-DD``.  Defaults to today PST.
            show_ui: When True (default), stream each ticker's analysis through
                the Rich Live display.  Set False for headless / programmatic use
                (falls back to ``propagate()`` with plain logging).

        Returns:
            A ``CycleResult`` persisted to ``cycles.jsonl``.
        """
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/Los_Angeles")
        if trade_date is None:
            trade_date = datetime.now(tz).strftime("%Y-%m-%d")

        tickers = self.effective_tickers
        if not tickers:
            logger.warning("No tickers configured — skipping cycle.")
            now_iso = datetime.now(timezone.utc).isoformat()
            snap = self.portfolio.snapshot()
            return CycleResult(
                trade_date=trade_date,
                started_at=now_iso,
                finished_at=now_iso,
                elapsed_seconds=0.0,
                signals=[],
                manager_thesis="Watchlist is empty.",
                manager_market_outlook="N/A",
                orders=[],
                portfolio_before=snap,
                portfolio_after=snap,
            )

        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()

        # Pre-fetch prices for every watchlist ticker and open position
        current_prices: Dict[str, float] = {}
        price_tickers = list(dict.fromkeys(
            list(self.portfolio.positions)
            + list(self.portfolio.short_positions)
            + tickers
        ))
        for ticker in price_tickers:
            price = self.portfolio.get_price(ticker)
            if price is not None:
                current_prices[ticker] = price

        portfolio_before = self.portfolio.snapshot(prices=current_prices)

        # Choose model tier before any LLM is instantiated
        tier = self._detect_market_regime(tickers, current_prices)
        self._apply_model_tier(tier)
        logger.info("Model tier: %s → %s", tier, self._ta_config["deep_think_llm"])

        if show_ui:
            result = self._run_cycle_with_display(
                tickers, trade_date, current_prices, portfolio_before,
                started_at, t0,
            )
        else:
            result = self._run_cycle_headless(
                tickers, trade_date, current_prices, portfolio_before,
                started_at, t0,
            )

        self._last_prices = {k: v for k, v in current_prices.items() if v}
        self._persist_cycle(result)
        return result

    # ------------------------------------------------------------------
    # Internal cycle implementations
    # ------------------------------------------------------------------

    def _run_cycle_with_display(
        self,
        tickers: List[str],
        trade_date: str,
        current_prices: Dict[str, float],
        portfolio_before: dict,
        started_at: str,
        t0: float,
    ) -> CycleResult:
        """One-shot cycle: creates its own display, runs, closes, prints summary."""
        from cli.stats_handler import StatsCallbackHandler
        from hedge_fund.display import HedgeFundDisplay, print_cycle_summary

        stats_handler = StatsCallbackHandler()
        ta = TradingAgentsGraph(
            debug=False, config=self._ta_config, callbacks=[stats_handler]
        )

        with HedgeFundDisplay(tickers, trade_date, portfolio_before) as display:
            result = self._run_cycle_on_display(
                display, ta, stats_handler, tickers, trade_date,
                current_prices, portfolio_before, started_at, t0,
            )

        print_cycle_summary(result)
        return result

    def _run_cycle_on_display(
        self,
        display: "HedgeFundDisplay",
        ta: TradingAgentsGraph,
        stats_handler: Any,
        tickers: List[str],
        trade_date: str,
        current_prices: Dict[str, float],
        portfolio_before: dict,
        started_at: str,
        t0: float,
    ) -> CycleResult:
        """Core cycle logic that writes into an already-open display."""
        signal_results: List[SignalResult] = []
        display.add_message("System", f"Starting cycle — {len(tickers)} tickers")

        for ticker in tickers:
            asset_type = _detect_asset_type(ticker)
            display.set_ticker_analyzing(ticker)
            display.add_message("System", f"Analysing {ticker} ({asset_type})…")
            try:
                final_state, rating = self._run_ticker_streamed(
                    ta, ticker, trade_date, asset_type, display, stats_handler
                )
                display.set_ticker_done(ticker, rating)
                display.add_message("System", f"{ticker} → {rating}")
                signal_results.append(
                    SignalResult(
                        ticker=ticker,
                        rating=rating,
                        thesis=final_state.get("final_trade_decision", ""),
                        asset_type=asset_type,
                        market_report=final_state.get("market_report", ""),
                        sentiment_report=final_state.get("sentiment_report", ""),
                        news_report=final_state.get("news_report", ""),
                        fundamentals_report=final_state.get("fundamentals_report", ""),
                        investment_plan=final_state.get("investment_plan", ""),
                        trader_plan=final_state.get("trader_investment_plan", ""),
                    )
                )
            except Exception as exc:
                logger.error("Analysis failed for %s: %s", ticker, exc)
                display.set_ticker_error(ticker, str(exc))
                display.add_message("Error", f"{ticker}: {exc}")
                signal_results.append(
                    SignalResult(
                        ticker=ticker, rating="Hold",
                        thesis=f"Analysis failed: {exc}",
                        asset_type=asset_type, error=str(exc),
                    )
                )

        display.set_phase("Calling Hedge Fund Manager LLM…")
        display.add_message("System", "All signals gathered — calling Manager…")
        signals_dict = {
            s.ticker: {
                "rating": s.rating,
                "thesis": s.thesis,
                "market_report": s.market_report,
                "fundamentals_report": s.fundamentals_report,
                "sentiment_report": s.sentiment_report,
                "news_report": s.news_report,
                "investment_plan": s.investment_plan,
                "trader_plan": s.trader_plan,
            }
            for s in signal_results
        }
        snapshot = self.portfolio.snapshot(prices=current_prices)
        decision = self.manager.decide(
            portfolio_snapshot=snapshot,
            signals=signals_dict,
            trade_date=trade_date,
            current_prices=current_prices,
        )
        display.set_manager_decision(decision.overall_thesis, decision.market_outlook)
        display.add_message("Manager", decision.overall_thesis[:200])

        display.set_phase("Executing orders…")
        order_results = self._execute_orders(decision, portfolio_before, current_prices, display)

        portfolio_after = self.portfolio.snapshot()
        elapsed = time.monotonic() - t0
        finished_at = datetime.now(timezone.utc).isoformat()

        result = CycleResult(
            trade_date=trade_date,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_seconds=elapsed,
            signals=signal_results,
            manager_thesis=decision.overall_thesis,
            manager_market_outlook=decision.market_outlook,
            orders=order_results,
            portfolio_before=portfolio_before,
            portfolio_after=portfolio_after,
        )
        display.set_complete(result)
        display.update_portfolio(portfolio_after)
        return result

    def _run_cycle_headless(
        self,
        tickers: List[str],
        trade_date: str,
        current_prices: Dict[str, float],
        portfolio_before: dict,
        started_at: str,
        t0: float,
    ) -> CycleResult:
        """Cycle using plain propagate() + logging (no UI)."""
        ta = TradingAgentsGraph(debug=False, config=self._ta_config)
        signal_results: List[SignalResult] = []

        for ticker in tickers:
            asset_type = _detect_asset_type(ticker)
            logger.info("  Analysing %s (%s)…", ticker, asset_type)
            try:
                final_state, rating = ta.propagate(
                    ticker, trade_date, asset_type=asset_type
                )
                signal_results.append(
                    SignalResult(
                        ticker=ticker,
                        rating=rating,
                        thesis=final_state.get("final_trade_decision", ""),
                        asset_type=asset_type,
                        market_report=final_state.get("market_report", ""),
                        sentiment_report=final_state.get("sentiment_report", ""),
                        news_report=final_state.get("news_report", ""),
                        fundamentals_report=final_state.get("fundamentals_report", ""),
                        investment_plan=final_state.get("investment_plan", ""),
                        trader_plan=final_state.get("trader_investment_plan", ""),
                    )
                )
                logger.info("  %s → %s", ticker, rating)
            except Exception as exc:
                logger.error("  Analysis failed for %s: %s", ticker, exc)
                signal_results.append(
                    SignalResult(
                        ticker=ticker,
                        rating="Hold",
                        thesis=f"Analysis failed: {exc}",
                        asset_type=asset_type,
                        error=str(exc),
                    )
                )

        signals_dict = {
            s.ticker: {
                "rating": s.rating,
                "thesis": s.thesis,
                "market_report": s.market_report,
                "fundamentals_report": s.fundamentals_report,
                "sentiment_report": s.sentiment_report,
                "news_report": s.news_report,
                "investment_plan": s.investment_plan,
                "trader_plan": s.trader_plan,
            }
            for s in signal_results
        }
        snapshot = self.portfolio.snapshot(prices=current_prices)
        decision = self.manager.decide(
            portfolio_snapshot=snapshot,
            signals=signals_dict,
            trade_date=trade_date,
            current_prices=current_prices,
        )
        order_results = self._execute_orders(decision, portfolio_before, current_prices)
        portfolio_after = self.portfolio.snapshot()
        elapsed = time.monotonic() - t0
        finished_at = datetime.now(timezone.utc).isoformat()

        result = CycleResult(
            trade_date=trade_date,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_seconds=elapsed,
            signals=signal_results,
            manager_thesis=decision.overall_thesis,
            manager_market_outlook=decision.market_outlook,
            orders=order_results,
            portfolio_before=portfolio_before,
            portfolio_after=portfolio_after,
        )
        logger.info("\n%s", result.summary())
        return result

    def _run_ticker_streamed(
        self,
        ta: TradingAgentsGraph,
        ticker: str,
        trade_date: str,
        asset_type: str,
        display: "HedgeFundDisplay",
        stats_handler: Any,
    ) -> Tuple[dict, str]:
        """Stream one ticker's LangGraph run and feed updates to the display.

        Replicates the essential side effects of ``TradingAgentsGraph.propagate()``
        (memory log, state file) but uses ``graph.stream()`` so the display
        receives live chunk updates instead of blocking until completion.
        """
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        ta.ticker = ticker
        ta._resolve_pending_entries(ticker)

        past_context = ta.memory_log.get_past_context(ticker)
        instrument_context = ta.resolve_instrument_context(ticker, asset_type)
        init_state = ta.propagator.create_initial_state(
            ticker,
            trade_date,
            asset_type=asset_type,
            past_context=past_context,
            instrument_context=instrument_context,
        )
        args = ta.propagator.get_graph_args(callbacks=[stats_handler])

        # Stream and feed the display
        _processed_ids: set = set()
        trace: List[dict] = []

        for chunk in ta.graph.stream(init_state, **args):
            # Messages → display feed
            for msg in chunk.get("messages", []):
                msg_id = getattr(msg, "id", None)
                if msg_id is not None:
                    if msg_id in _processed_ids:
                        continue
                    _processed_ids.add(msg_id)

                content = _extract_text(getattr(msg, "content", None))

                if isinstance(msg, HumanMessage):
                    if content and content.strip() not in ("", "Continue"):
                        display.add_message("User", content)
                elif isinstance(msg, ToolMessage):
                    if content:
                        display.add_message("Data", content[:200])
                elif isinstance(msg, AIMessage):
                    if content:
                        display.add_message("Agent", content)
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            if isinstance(tc, dict):
                                display.add_tool_call(tc["name"], tc.get("args", {}))
                            else:
                                display.add_tool_call(
                                    tc.name, getattr(tc, "args", {})
                                )

            # Report sections → analysis panel
            for key in (
                "market_report", "sentiment_report", "news_report",
                "fundamentals_report", "investment_plan",
                "trader_investment_plan", "final_trade_decision",
            ):
                if chunk.get(key):
                    display.update_report(key, chunk[key])

            display.update_stats(stats_handler.get_stats())
            trace.append(chunk)

        # Merge per-node deltas into final state (same as CLI)
        final_state: dict = {}
        for chunk in trace:
            final_state.update(chunk)

        # Replicate propagate() post-processing
        ta.curr_state = final_state
        ta._log_state(trade_date, final_state)
        ta.memory_log.store_decision(
            ticker=ticker,
            trade_date=trade_date,
            final_trade_decision=final_state["final_trade_decision"],
        )
        rating = ta.process_signal(final_state["final_trade_decision"])
        return final_state, rating

    def _execute_orders(
        self,
        decision: ManagerDecision,
        portfolio_before: dict,
        current_prices: Dict[str, float],
        display: Optional["HedgeFundDisplay"] = None,
    ) -> List[OrderResult]:
        """Execute the manager's orders on the paper portfolio."""
        order_results: List[OrderResult] = []

        for order in decision.orders:
            price = current_prices.get(order.ticker) or self.portfolio.get_price(
                order.ticker
            )

            if order.action == "hold":
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="hold",
                        reasoning=order.reasoning,
                        pct_of_portfolio=None,
                        price=price,
                        shares=None,
                        value=None,
                        executed=True,
                    )
                )
                continue

            if price is None:
                logger.error(
                    "Cannot %s %s — price unavailable.",
                    order.action.upper(), order.ticker,
                )
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action=order.action,
                        reasoning=order.reasoning,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=None,
                        shares=None,
                        value=None,
                        executed=False,
                        error="Price unavailable",
                    )
                )
                if display:
                    display.add_message(
                        "Error", f"Price unavailable for {order.ticker}"
                    )
                continue

            if order.action == "buy":
                alloc_pct = (order.pct_of_portfolio or 10.0) / 100.0
                alloc_dollars = portfolio_before["total_value"] * alloc_pct
                shares = alloc_dollars / price
                ok = self.portfolio.buy(order.ticker, shares, price)
                val = shares * price
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="buy",
                        reasoning=order.reasoning,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=price,
                        shares=shares if ok else None,
                        value=val if ok else None,
                        executed=ok,
                        error=None if ok else "Buy rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    display.add_message(
                        "Order",
                        f"{status} BUY {order.ticker} ${val:,.2f} @ ${price:.4f}",
                    )

            elif order.action == "sell":
                pos = self.portfolio.positions.get(order.ticker)
                shares_held = pos.shares if pos else 0.0
                ok = self.portfolio.sell(order.ticker, price)
                val = shares_held * price
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="sell",
                        reasoning=order.reasoning,
                        pct_of_portfolio=None,
                        price=price,
                        shares=shares_held if ok else None,
                        value=val if ok else None,
                        executed=ok,
                        error=None if ok else "Sell rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    display.add_message(
                        "Order",
                        f"{status} SELL {order.ticker} ${val:,.2f} @ ${price:.4f}",
                    )

            elif order.action == "short":
                alloc_pct = (order.pct_of_portfolio or 10.0) / 100.0
                alloc_dollars = portfolio_before["total_value"] * alloc_pct
                shares = alloc_dollars / price
                ok = self.portfolio.short(order.ticker, shares, price)
                val = shares * price
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="short",
                        reasoning=order.reasoning,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=price,
                        shares=shares if ok else None,
                        value=val if ok else None,
                        executed=ok,
                        error=None if ok else "Short rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    display.add_message(
                        "Order",
                        f"{status} SHORT {order.ticker} ${val:,.2f} @ ${price:.4f}",
                    )

            elif order.action == "cover":
                pos = self.portfolio.short_positions.get(order.ticker)
                shares_held = pos.shares if pos else 0.0
                ok = self.portfolio.cover(order.ticker, price)
                val = shares_held * price
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="cover",
                        reasoning=order.reasoning,
                        pct_of_portfolio=None,
                        price=price,
                        shares=shares_held if ok else None,
                        value=val if ok else None,
                        executed=ok,
                        error=None if ok else "Cover rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    display.add_message(
                        "Order",
                        f"{status} COVER {order.ticker} ${val:,.2f} @ ${price:.4f}",
                    )

        return order_results

    def get_status(self) -> dict:
        """Return the current portfolio snapshot and the last persisted cycle.

        Useful for dashboards or external agents polling the manager state.
        """
        return {
            "portfolio": self.portfolio.snapshot(),
            "watchlist": self.effective_tickers,
            "last_cycle": self._load_last_cycle(),
        }

    def start(self, run_once: bool = False, show_ui: bool = True) -> None:
        """Start the scheduler loop (blocking).

        Equivalent to ``python -m hedge_fund.main [--run-now]`` but callable
        programmatically.

        Args:
            run_once: When True, execute one cycle immediately and return.
            show_ui: When True (default), use the persistent Rich Live display.
        """
        if show_ui:
            self._start_with_live_display(run_once=run_once)
        else:
            run_scheduler(
                lambda: self.run_cycle(show_ui=False),
                run_once=run_once,
                crypto_24_7=self.crypto_24_7,
            )

    def _start_with_live_display(self, run_once: bool = False) -> None:
        """Run the scheduler with ONE persistent Rich Live display for the whole session."""
        import hedge_fund.scheduler as sched
        from hedge_fund.display import HedgeFundDisplay
        from cli.stats_handler import StatsCallbackHandler
        from zoneinfo import ZoneInfo

        TZ = ZoneInfo("America/Los_Angeles")
        sched.reset()
        sched.setup_signals()

        from hedge_fund.config import MARKET_OPEN_HOUR, MARKET_CLOSE_HOUR, CYCLE_INTERVAL_MINUTES
        if self.crypto_24_7:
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

        tickers = list(self.effective_tickers)
        trade_date = datetime.now(TZ).strftime("%Y-%m-%d")
        portfolio_snap = self.portfolio.snapshot()

        with HedgeFundDisplay(tickers, trade_date, portfolio_snap) as display:
            while not sched.is_shutdown_requested():
                now = sched.now_local()
                crypto_24_7 = is_crypto_only_watchlist(list(self.effective_tickers))

                if sched.is_market_open(now, crypto_24_7=crypto_24_7):
                    trade_date = now.strftime("%Y-%m-%d")
                    tickers = list(self.effective_tickers)
                    portfolio_snap = self.portfolio.snapshot()
                    display.reset_for_cycle(tickers, trade_date, portfolio_snap)

                    logger.info("━" * 72)
                    logger.info(
                        "CYCLE START  %s  |  tickers: %s",
                        now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        ", ".join(tickers),
                    )
                    logger.info(
                        "Portfolio    total=$%.2f  cash=$%.2f  positions=%d  realized P&L=$%.2f",
                        portfolio_snap.get("total_value", 0),
                        portfolio_snap.get("cash", 0),
                        len(portfolio_snap.get("positions", {})),
                        portfolio_snap.get("realized_pnl", 0),
                    )

                    t0 = time.monotonic()
                    started_at = datetime.now(timezone.utc).isoformat()
                    current_prices: Dict[str, float] = {}
                    for ticker in tickers:
                        price = self.portfolio.get_price(ticker)
                        if price:
                            current_prices[ticker] = price

                    if current_prices:
                        logger.info(
                            "Prices       %s",
                            "  ".join(f"{t}=${p:,.2f}" for t, p in current_prices.items()),
                        )

                    # Choose model tier before creating the graph
                    tier = self._detect_market_regime(tickers, current_prices)
                    self._apply_model_tier(tier)
                    display.add_message(
                        "System",
                        f"Model tier: {tier} ({self._ta_config['deep_think_llm']})",
                    )

                    stats_handler = StatsCallbackHandler()
                    ta = TradingAgentsGraph(
                        debug=False, config=self._ta_config, callbacks=[stats_handler]
                    )

                    try:
                        result = self._run_cycle_on_display(
                            display, ta, stats_handler, tickers, trade_date,
                            current_prices, portfolio_snap, started_at, t0,
                        )
                        self._persist_cycle(result)
                        self._last_prices = {k: v for k, v in current_prices.items() if v}

                        # Summarise the cycle outcome
                        after = result.portfolio_after
                        signals_str = "  ".join(
                            f"{s.ticker}→{s.rating}" for s in result.signals
                        )
                        orders_str = (
                            "  ".join(
                                f"{o.action.upper()} {o.ticker}"
                                + (f" x{o.shares:.4f}" if o.shares is not None else "")
                                + (f" @${o.price:,.2f}" if o.price is not None else "")
                                for o in result.orders
                                if o.executed and o.action != "hold"
                            ) or "no trades"
                        )
                        logger.info(
                            "CYCLE END    elapsed=%.0fs  |  signals: %s",
                            result.elapsed_seconds, signals_str or "none",
                        )
                        logger.info(
                            "Manager      outlook: %s", result.manager_market_outlook or "—",
                        )
                        logger.info(
                            "Manager      thesis: %s",
                            (result.manager_thesis or "—")[:300],
                        )
                        logger.info(
                            "Orders       %s", orders_str,
                        )
                        logger.info(
                            "Portfolio    total=$%.2f  cash=$%.2f  realized P&L=$%.2f",
                            after.get("total_value", 0),
                            after.get("cash", 0),
                            after.get("realized_pnl", 0),
                        )
                    except Exception as exc:
                        logger.error("Cycle error: %s", exc, exc_info=True)
                        display.add_message("Error", f"Cycle failed: {exc}")

                    if sched.is_shutdown_requested() or run_once:
                        break

                    next_run = sched.next_cycle_time(crypto_24_7=crypto_24_7)
                    wait_min = int((next_run - sched.now_local()).total_seconds() / 60)
                    logger.info(
                        "Next cycle at %s (in %d min).",
                        next_run.strftime("%H:%M %Z"), wait_min,
                    )
                    logger.info("━" * 72)
                    display.set_waiting(next_run)
                    sched._sleep_until(next_run)
                else:
                    next_run = sched.next_cycle_time(crypto_24_7=crypto_24_7)
                    wait_min = int((next_run - sched.now_local()).total_seconds() / 60)
                    logger.info(
                        "Market closed. Next cycle at %s (in %d min).",
                        next_run.strftime("%H:%M %Z"), wait_min,
                    )
                    display.set_waiting(next_run)
                    sched._sleep_until(next_run)

                    if run_once:
                        break

        logger.info("Hedge Fund Manager stopped.")

    # ------------------------------------------------------------------
    # Market-regime / model-tier helpers
    # ------------------------------------------------------------------

    def _detect_market_regime(
        self,
        tickers: List[str],
        current_prices: Dict[str, float],
    ) -> str:
        """Return ``'active'`` or ``'quiet'`` based on last-cycle orders and price moves.

        Active conditions (either triggers it):
        - The most recent persisted cycle contained a Buy or Sell order.
        - Any ticker has moved >= PRICE_MOVE_THRESHOLD_PCT since the last cycle.
        """
        from hedge_fund.config import PRICE_MOVE_THRESHOLD_PCT

        # 1. Last cycle had a Buy or Sell
        last = self._load_last_cycle()
        if last:
            for order in last.get("orders", []):
                if order.get("action", "").lower() in ("buy", "sell"):
                    logger.info(
                        "Regime → active (last cycle had a %s order for %s)",
                        order["action"], order.get("ticker", "?"),
                    )
                    return "active"

        # 2. Price move >= threshold on any ticker
        threshold = PRICE_MOVE_THRESHOLD_PCT / 100.0
        for ticker in tickers:
            last_price = self._last_prices.get(ticker)
            current_price = current_prices.get(ticker)
            if last_price and current_price and last_price > 0:
                pct_move = abs(current_price - last_price) / last_price
                if pct_move >= threshold:
                    logger.info(
                        "Regime → active (%s moved %.2f%% >= %.1f%% threshold)",
                        ticker, pct_move * 100, PRICE_MOVE_THRESHOLD_PCT,
                    )
                    return "active"

        logger.info("Regime → quiet (no significant movement or orders)")
        return "quiet"

    def _apply_model_tier(self, tier: str) -> None:
        """Update ``_ta_config`` and the manager's LLM to match *tier*.

        Args:
            tier: ``'active'`` → deepseek-reasoner, ``'quiet'`` → deepseek-v4-flash.
        """
        from hedge_fund.config import ACTIVE_THINK_LLM, QUIET_THINK_LLM

        model = ACTIVE_THINK_LLM if tier == "active" else QUIET_THINK_LLM
        self._ta_config["deep_think_llm"] = model
        self._ta_config["quick_think_llm"] = model
        self.manager.update_model(model, self._ta_config)
        logger.info("Model tier: %s → %s", tier, model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _persist_cycle(self, result: CycleResult) -> None:
        """Append the cycle result to cycles.jsonl and write a markdown audit file."""
        try:
            from tradingagents.sentiment.calibration import record_cycle_outcomes
            from tradingagents.sentiment.store import SentimentStore

            record_cycle_outcomes(result, store=SentimentStore())
        except Exception as exc:
            logger.warning("Could not record sentiment cycle outcomes: %s", exc)

        try:
            CYCLES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(CYCLES_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.to_dict(), default=str) + "\n")
        except Exception as exc:
            logger.warning("Could not persist cycle result: %s", exc)

        try:
            self._write_audit_log(result)
        except Exception as exc:
            logger.warning("Could not write audit log: %s", exc)

    def _write_audit_log(self, result: CycleResult) -> None:
        """Write a full human-readable markdown audit file for this cycle.

        One file per cycle at ``AUDIT_DIR/YYYY-MM-DD_HHMM.md``.  Contains
        every agent's output (4 analyst reports, research plan, trader plan,
        PM final decision) plus the manager's orders and portfolio state.
        """
        from hedge_fund.config import AUDIT_DIR

        AUDIT_DIR.mkdir(parents=True, exist_ok=True)

        # Derive a filename from the cycle start time
        try:
            from datetime import datetime as _dt
            started = _dt.fromisoformat(result.started_at.replace("Z", "+00:00"))
            from zoneinfo import ZoneInfo as _ZI
            pdt = started.astimezone(_ZI("America/Los_Angeles"))
            filename = pdt.strftime("%Y-%m-%d_%H%M") + ".md"
        except Exception:
            filename = f"{result.trade_date}_cycle.md"

        lines: List[str] = [
            f"# Hedge Fund Audit — {result.trade_date}",
            "",
            f"**Cycle started**: {result.started_at}",
            f"**Cycle finished**: {result.finished_at}",
            f"**Elapsed**: {result.elapsed_seconds:.0f}s",
            f"**Tickers analysed**: {', '.join(s.ticker for s in result.signals)}",
            "",
            "---",
            "",
        ]

        # ── Per-ticker: full agent stack ───────────────────────────────
        for sig in result.signals:
            lines += [
                f"## {sig.ticker} — {sig.rating} ({sig.asset_type})",
                "",
            ]
            if sig.error:
                lines += [f"> **Error**: {sig.error}", ""]
                continue

            for section_title, content in (
                ("Market / Technical Analyst", sig.market_report),
                ("Fundamentals Analyst", sig.fundamentals_report),
                ("Sentiment Analyst", sig.sentiment_report),
                ("News Analyst", sig.news_report),
                ("Research Manager — Investment Plan", sig.investment_plan),
                ("Trader — Proposal", sig.trader_plan),
            ):
                if content and content.strip():
                    lines += [f"### {section_title}", "", content.strip(), ""]

            lines += [
                "### ★ Portfolio Manager Final Decision (highest weight)",
                "",
                sig.thesis.strip() if sig.thesis else "(unavailable)",
                "",
                "---",
                "",
            ]

        # ── Hedge Fund Manager decision ────────────────────────────────
        lines += [
            "## Hedge Fund Manager Decision",
            "",
            f"**Market Outlook**: {result.manager_market_outlook}",
            "",
            result.manager_thesis.strip() if result.manager_thesis else "(unavailable)",
            "",
            "### Orders",
            "",
        ]

        executed = [o for o in result.orders if o.executed and o.action != "hold"]
        if executed:
            lines += [
                "| Action | Ticker | Shares | Price | Value | Reasoning |",
                "|--------|--------|--------|-------|-------|-----------|",
            ]
            for o in executed:
                shares = f"{o.shares:.6f}" if o.shares is not None else "—"
                price = f"${o.price:,.2f}" if o.price else "—"
                value = f"${o.value:,.2f}" if o.value else "—"
                lines.append(
                    f"| {o.action.upper()} | {o.ticker} | {shares} | {price} | {value} | {o.reasoning} |"
                )
            lines.append("")
        else:
            lines += ["*No trades executed this cycle.*", ""]

        # ── Portfolio before / after ───────────────────────────────────
        before = result.portfolio_before
        after = result.portfolio_after
        lines += [
            "### Portfolio",
            "",
            f"| | Before | After |",
            f"|---|---|---|",
            f"| Total Value | ${before['total_value']:,.2f} | ${after['total_value']:,.2f} |",
            f"| Cash | ${before['cash']:,.2f} | ${after['cash']:,.2f} |",
            f"| Realized P&L | ${before['realized_pnl']:+,.2f} | ${after['realized_pnl']:+,.2f} |",
            f"| Long Positions | {len(before.get('positions', {}))} | {len(after.get('positions', {}))} |",
            f"| Short Positions | {len(before.get('short_positions', {}))} | {len(after.get('short_positions', {}))} |",
            "",
        ]

        if after.get("short_positions"):
            lines += ["#### Open Short Positions (after cycle)", ""]
            lines += [
                "| Ticker | Shares | Entry Price | Current Price | Unrealized P&L |",
                "|--------|--------|-------------|---------------|----------------|",
            ]
            for ticker, pos in after["short_positions"].items():
                unr = pos.get("unrealized_pnl")
                lines.append(
                    f"| {ticker} | {pos['shares']:.6f} | ${pos['entry_price']:,.2f} | "
                    f"${pos.get('current_price') or 0:,.2f} | "
                    f"${unr:+,.2f} |" if unr is not None else f"| {ticker} | {pos['shares']:.6f} | ${pos['entry_price']:,.2f} | — | — |"
                )
            lines.append("")

        audit_file = AUDIT_DIR / filename
        audit_file.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Audit log → %s", audit_file)

    def _load_last_cycle(self) -> Optional[dict]:
        """Read the most recent cycle from cycles.jsonl, or None."""
        if not CYCLES_PATH.exists():
            return None
        try:
            lines = CYCLES_PATH.read_text(encoding="utf-8").splitlines()
            for line in reversed(lines):
                line = line.strip()
                if line:
                    return json.loads(line)
        except Exception as exc:
            logger.warning("Could not read cycles log: %s", exc)
        return None
