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
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

from tradingagents.agents.utils.risk_report import build_risk_report
from tradingagents.agents.utils.context import (
    FundPolicy,
    MarketSnapshot,
    PositionState,
    TickerBrief,
)

from hedge_fund.config import (
    CYCLES_PATH,
    HF_HOME,
    HOLDING_HORIZON,
    MAX_POSITION_PCT,
    MONITOR_TRIGGER_COOLDOWN_MINUTES,
    SWING_STOP_ATR_MULTIPLE,
    TICKER_CONCURRENCY,
    TRADINGAGENTS_CONFIG_OVERRIDES,
)
from hedge_fund.manager import HedgeFundManager, ManagerDecision, Order
from hedge_fund.monitor import Monitor, Trigger
from hedge_fund.portfolio import Portfolio
from hedge_fund.scheduler import is_crypto_only_watchlist, run_scheduler
from hedge_fund.trade_rules import ForcedExit, build_position_plan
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
    catalyst_report: str = ""        # catalyst analyst (news + fundamentals)
    draft_decision: str = ""         # instrument PM, pre-critique
    red_team_critique: str = ""      # red team's attack on the draft
    # Superseded by catalyst_report; populated only when an older graph ran.
    news_report: str = ""
    fundamentals_report: str = ""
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
    trigger_reasons: Dict[str, str] = field(default_factory=dict)
    forced_exits: List[ForcedExit] = field(default_factory=list)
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

        if self.forced_exits:
            lines += ["", "Forced exits:"]
            for exit_ in self.forced_exits:
                lines.append(
                    f"  {exit_.action.upper():4s} {exit_.ticker:12s} "
                    f"@ ${exit_.price:,.4f}  — {exit_.reason}"
                )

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
        realized_delta = (
            self.portfolio_after["realized_pnl"] - self.portfolio_before["realized_pnl"]
        )
        realized_sign = "+" if realized_delta >= 0 else ""
        lines += [
            "",
            f"Portfolio: ${before:,.2f} → ${after:,.2f}  ({pnl_sign}${self.cycle_pnl:,.2f})",
            f"Cash: ${self.portfolio_after['cash']:,.2f}",
            f"Realized this cycle: {realized_sign}${realized_delta:,.2f}",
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

        # Fast intraday monitor (alert-only) — drives trigger cycles
        self.monitor = Monitor()

        # Tickers force-exited recently (monitor or cycle) — block same-cycle re-entry
        self._reentry_blocked_until: Dict[str, datetime] = {}
        self._pending_monitor_exits: List[ForcedExit] = []

        # Prices from the previous cycle — used by the regime detector
        self._last_prices: Dict[str, float] = {}

        # Graph cache keyed by (deep, quick) model pair so a model-tier flip
        # reuses an existing graph instead of rebuilding LLM clients each cycle
        self._graph_cache: Dict[Tuple[str, str], Tuple[TradingAgentsGraph, Any]] = {}

        # Serialises memory-log reads/writes across parallel ticker workers
        self._memory_lock = threading.Lock()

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
        tickers: Optional[List[str]] = None,
        trigger_context: Optional[Dict[str, str]] = None,
        _display: Optional["HedgeFundDisplay"] = None,
    ) -> CycleResult:
        """Run one full analysis + trading cycle.

        Args:
            trade_date: Date string ``YYYY-MM-DD``.  Defaults to today PST.
            show_ui: When True (default), stream each ticker's analysis through
                the Rich Live display.  Set False for headless / programmatic use
                (falls back to ``propagate()`` with plain logging).
            tickers: Optional watchlist subset to analyse (used for monitor
                trigger cycles). Defaults to the full effective watchlist.
            trigger_context: Optional ``{ticker: reason}`` mapping explaining
                why each ticker was triggered; logged and persisted with the
                cycle result.
            _display: Internal — an already-open persistent display to write
                into (used by the live scheduler loop).

        Returns:
            A ``CycleResult`` persisted to ``cycles.jsonl``.
        """
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/Los_Angeles")
        if trade_date is None:
            trade_date = datetime.now(tz).strftime("%Y-%m-%d")

        tickers = (
            [t.upper() for t in tickers] if tickers else self.effective_tickers
        )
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

        if trigger_context:
            logger.info(
                "Trigger cycle — %s",
                "  ".join(f"{t}: {r}" for t, r in trigger_context.items()),
            )

        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()

        # Pre-fetch prices for every cycle ticker and open position in one
        # batched yfinance call; these are reused for snapshots and orders.
        price_tickers = list(dict.fromkeys(
            list(self.portfolio.positions)
            + list(self.portfolio.short_positions)
            + tickers
        ))
        current_prices = self.portfolio.get_prices(price_tickers)

        # Snapshot before mechanical exits so audits show the pre-exit book
        # and forced exits (realized P&L) are attributable to this cycle.
        portfolio_before = self.portfolio.snapshot(prices=current_prices)

        forced_exits = self.portfolio.enforce_exits(prices=current_prices)
        for exit_ in forced_exits:
            logger.info(
                "FORCED EXIT %s %s @ $%.4f — %s (%s)",
                exit_.action.upper(),
                exit_.ticker,
                exit_.price,
                exit_.reason,
                exit_.plan.summary(),
            )

        # Fold in any monitor exits that fired since the last cycle, then clear.
        monitor_exits = list(self._pending_monitor_exits)
        self._pending_monitor_exits.clear()
        all_forced = list(forced_exits) + monitor_exits
        self._block_reentry([e.ticker for e in all_forced])
        reentry_blocked = self._active_reentry_blocked()

        # Size orders from the post-exit book (matches manager risk view).
        sizing_snapshot = self.portfolio.snapshot(prices=current_prices)

        # Choose model tier before any LLM is instantiated
        tier = self._detect_market_regime(tickers, current_prices)
        self._apply_model_tier(tier)

        if _display is not None:
            ta, stats_handler = self._get_graph()
            result = self._run_cycle_on_display(
                _display, ta, stats_handler, tickers, trade_date,
                current_prices, portfolio_before, started_at, t0,
                trigger_context=trigger_context,
                forced_exits=all_forced,
                reentry_blocked=reentry_blocked,
                sizing_snapshot=sizing_snapshot,
            )
        elif show_ui:
            result = self._run_cycle_with_display(
                tickers, trade_date, current_prices, portfolio_before,
                started_at, t0, trigger_context=trigger_context,
                forced_exits=all_forced,
                reentry_blocked=reentry_blocked,
                sizing_snapshot=sizing_snapshot,
            )
        else:
            result = self._run_cycle_headless(
                tickers, trade_date, current_prices, portfolio_before,
                started_at, t0, trigger_context=trigger_context,
                forced_exits=all_forced,
                reentry_blocked=reentry_blocked,
                sizing_snapshot=sizing_snapshot,
            )

        self._last_prices = {k: v for k, v in current_prices.items() if v}
        self.monitor.record_analysis(
            {t: current_prices[t] for t in tickers if current_prices.get(t)}
        )
        self._persist_cycle(result)
        return result

    # ------------------------------------------------------------------
    # Internal cycle implementations
    # ------------------------------------------------------------------

    def _get_graph(self) -> Tuple[TradingAgentsGraph, Any]:
        """Return a (graph, stats_handler) pair for the current model tier.

        Graphs are cached per (deep, quick) model pair so consecutive cycles
        reuse the compiled graph and LLM clients instead of rebuilding them.
        """
        from cli.stats_handler import StatsCallbackHandler

        key = (
            self._ta_config["deep_think_llm"],
            self._ta_config["quick_think_llm"],
        )
        cached = self._graph_cache.get(key)
        if cached is None:
            stats_handler = StatsCallbackHandler()
            ta = TradingAgentsGraph(
                debug=False, config=dict(self._ta_config), callbacks=[stats_handler]
            )
            cached = (ta, stats_handler)
            self._graph_cache[key] = cached
        return cached

    def _run_cycle_with_display(
        self,
        tickers: List[str],
        trade_date: str,
        current_prices: Dict[str, float],
        portfolio_before: dict,
        started_at: str,
        t0: float,
        trigger_context: Optional[Dict[str, str]] = None,
        forced_exits: Optional[List[ForcedExit]] = None,
        reentry_blocked: Optional[set] = None,
        sizing_snapshot: Optional[dict] = None,
    ) -> CycleResult:
        """One-shot cycle: creates its own display, runs, closes, prints summary."""
        from hedge_fund.display import HedgeFundDisplay, print_cycle_summary

        ta, stats_handler = self._get_graph()

        with HedgeFundDisplay(tickers, trade_date, portfolio_before) as display:
            result = self._run_cycle_on_display(
                display, ta, stats_handler, tickers, trade_date,
                current_prices, portfolio_before, started_at, t0,
                trigger_context=trigger_context,
                forced_exits=forced_exits,
                reentry_blocked=reentry_blocked,
                sizing_snapshot=sizing_snapshot,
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
        trigger_context: Optional[Dict[str, str]] = None,
        forced_exits: Optional[List[ForcedExit]] = None,
        reentry_blocked: Optional[set] = None,
        sizing_snapshot: Optional[dict] = None,
    ) -> CycleResult:
        """Core cycle logic that writes into an already-open display."""
        display.add_message("System", f"Starting cycle — {len(tickers)} tickers")
        if trigger_context:
            for ticker, reason in trigger_context.items():
                display.add_message("Monitor", f"{ticker} triggered: {reason}")
        for exit_ in forced_exits or []:
            display.add_message(
                "Exit",
                f"FORCED {exit_.action.upper()} {exit_.ticker} @ ${exit_.price:,.4f} "
                f"— {exit_.reason}",
            )

        signal_results = self._gather_signals(
            ta, tickers, trade_date, stats_handler=stats_handler, display=display,
            brief_ctx={
                "snapshot": sizing_snapshot,
                "current_prices": current_prices,
                "trigger_context": trigger_context,
                "forced_exits": forced_exits,
            },
        )

        display.set_phase("Calling Hedge Fund Manager LLM…")
        display.add_message("System", "All signals gathered — calling Manager…")
        signals_dict = {
            s.ticker: {
                "rating": s.rating,
                "thesis": s.thesis,
                "market_report": s.market_report,
                "catalyst_report": s.catalyst_report,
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
        order_results = self._execute_orders(
            decision,
            sizing_snapshot or snapshot,
            current_prices,
            display,
            signals=signals_dict,
            reentry_blocked=reentry_blocked,
        )

        portfolio_after = self.portfolio.snapshot(prices=current_prices)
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
            trigger_reasons=trigger_context or {},
            forced_exits=list(forced_exits or []),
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
        trigger_context: Optional[Dict[str, str]] = None,
        forced_exits: Optional[List[ForcedExit]] = None,
        reentry_blocked: Optional[set] = None,
        sizing_snapshot: Optional[dict] = None,
    ) -> CycleResult:
        """Cycle using plain graph invocation + logging (no UI)."""
        ta, stats_handler = self._get_graph()
        signal_results = self._gather_signals(
            ta, tickers, trade_date, stats_handler=stats_handler,
            brief_ctx={
                "snapshot": sizing_snapshot,
                "current_prices": current_prices,
                "trigger_context": trigger_context,
                "forced_exits": forced_exits,
            },
        )

        signals_dict = {
            s.ticker: {
                "rating": s.rating,
                "thesis": s.thesis,
                "market_report": s.market_report,
                "catalyst_report": s.catalyst_report,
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
        order_results = self._execute_orders(
            decision,
            sizing_snapshot or snapshot,
            current_prices,
            signals=signals_dict,
            reentry_blocked=reentry_blocked,
        )
        portfolio_after = self.portfolio.snapshot(prices=current_prices)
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
            trigger_reasons=trigger_context or {},
            forced_exits=list(forced_exits or []),
        )
        logger.info("\n%s", result.summary())
        return result

    def _gather_signals(
        self,
        ta: TradingAgentsGraph,
        tickers: List[str],
        trade_date: str,
        stats_handler: Any = None,
        display: Optional["HedgeFundDisplay"] = None,
        brief_ctx: Optional[dict] = None,
    ) -> List[SignalResult]:
        """Analyse *tickers* and return one SignalResult per ticker, in order.

        Runs up to ``TICKER_CONCURRENCY`` per-ticker graphs in parallel.
        With a display and a single ticker, the run is streamed live;
        parallel runs report per-ticker status updates instead.
        """
        def _signal_from_state(ticker: str, asset_type: str, final_state: dict, rating: str) -> SignalResult:
            return SignalResult(
                ticker=ticker,
                rating=rating,
                thesis=final_state.get("final_trade_decision", ""),
                asset_type=asset_type,
                market_report=final_state.get("market_report", ""),
                sentiment_report=final_state.get("sentiment_report", ""),
                catalyst_report=final_state.get("catalyst_report", ""),
                draft_decision=final_state.get("draft_decision", ""),
                red_team_critique=final_state.get("red_team_critique", ""),
                news_report=final_state.get("news_report", ""),
                fundamentals_report=final_state.get("fundamentals_report", ""),
                investment_plan=final_state.get("investment_plan", ""),
                trader_plan=final_state.get("trader_investment_plan", ""),
            )

        def _error_signal(ticker: str, asset_type: str, exc: Exception) -> SignalResult:
            return SignalResult(
                ticker=ticker,
                rating="Hold",
                thesis=f"Analysis failed: {exc}",
                asset_type=asset_type,
                error=str(exc),
            )

        stream = display is not None and len(tickers) == 1

        def _analyze(ticker: str) -> SignalResult:
            asset_type = _detect_asset_type(ticker)
            logger.info("  Analysing %s (%s)…", ticker, asset_type)
            if display:
                display.add_message("System", f"Analysing {ticker} ({asset_type})…")
            try:
                if stream:
                    display.set_ticker_analyzing(ticker)
                    final_state, rating = self._run_ticker_streamed(
                        ta, ticker, trade_date, asset_type, display, stats_handler,
                        brief_ctx=brief_ctx,
                    )
                else:
                    final_state, rating = self._analyze_ticker(
                        ta, ticker, trade_date, asset_type, stats_handler,
                        brief_ctx=brief_ctx,
                    )
                logger.info("  %s → %s", ticker, rating)
                if display:
                    display.set_ticker_done(ticker, rating)
                    display.add_message("System", f"{ticker} → {rating}")
                    if stats_handler is not None:
                        display.update_stats(stats_handler.get_stats())
                return _signal_from_state(ticker, asset_type, final_state, rating)
            except Exception as exc:
                logger.error("Analysis failed for %s: %s", ticker, exc)
                if display:
                    display.set_ticker_error(ticker, str(exc))
                    display.add_message("Error", f"{ticker}: {exc}")
                return _error_signal(ticker, asset_type, exc)

        max_workers = max(1, min(TICKER_CONCURRENCY, len(tickers)))
        if max_workers == 1 or len(tickers) == 1:
            return [_analyze(ticker) for ticker in tickers]

        if display:
            display.set_tickers_analysing(tickers)

        results: Dict[str, SignalResult] = {}
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="ticker-analysis"
        ) as pool:
            futures = {pool.submit(_analyze, ticker): ticker for ticker in tickers}
            for future in as_completed(futures):
                signal = future.result()
                results[signal.ticker] = signal
        return [results[ticker] for ticker in tickers]

    def _analyze_ticker(
        self,
        ta: TradingAgentsGraph,
        ticker: str,
        trade_date: str,
        asset_type: str,
        stats_handler: Any = None,
        brief_ctx: Optional[dict] = None,
    ) -> Tuple[dict, str]:
        """Run one ticker's graph without mutating shared TradingAgentsGraph state.

        Thread-safe replacement for ``ta.propagate()``: the compiled LangGraph
        supports concurrent invocations, so this only needs to keep memory-log
        access serialised and avoid the instance attributes (``ta.ticker``,
        ``ta.curr_state``) that ``propagate()`` mutates.
        """
        with self._memory_lock:
            ta._resolve_pending_entries(ticker)
            past_context = ta.memory_log.get_past_context(ticker)

        instrument_context = ta.resolve_instrument_context(ticker, asset_type)
        _brief, _risk = self._brief_for(
            ticker, trade_date, past_context, instrument_context, brief_ctx
        )
        init_state = ta.propagator.create_initial_state(
            ticker,
            trade_date,
            asset_type=asset_type,
            past_context=past_context,
            instrument_context=instrument_context,
            ticker_brief=_brief,
            risk_report=_risk,
        )
        args = ta.propagator.get_graph_args(
            callbacks=[stats_handler] if stats_handler else None
        )
        final_state = ta.graph.invoke(init_state, **args)

        ta._log_state(trade_date, final_state, ticker=ticker)
        with self._memory_lock:
            ta.memory_log.store_decision(
                ticker=ticker,
                trade_date=trade_date,
                final_trade_decision=final_state["final_trade_decision"],
            )
        rating = ta.process_signal(final_state["final_trade_decision"])
        return final_state, rating

    # ------------------------------------------------------------------
    # Desk context
    # ------------------------------------------------------------------

    def _brief_for(
        self,
        ticker: str,
        trade_date: str,
        past_context: str,
        instrument_context: str,
        brief_ctx: Optional[dict],
    ) -> Tuple[str, str]:
        """Build ``(ticker_brief, risk_report)``, tolerating a missing bundle.

        Runs without ``brief_ctx`` (direct programmatic calls, tests) by
        falling back to a live portfolio snapshot, so the graph still sees
        position state even outside a full cycle.
        """
        ctx = brief_ctx or {}
        prices = ctx.get("current_prices") or {}
        snapshot = ctx.get("snapshot")
        if snapshot is None:
            try:
                snapshot = self.portfolio.snapshot(prices=prices)
            except Exception as exc:  # noqa: BLE001 — context is best-effort
                logger.debug("Could not snapshot portfolio for brief: %s", exc)
                return "", ""
        try:
            brief = self._build_ticker_brief(
                ticker=ticker,
                trade_date=trade_date,
                past_context=past_context,
                instrument_context=instrument_context,
                snapshot=snapshot,
                current_prices=prices,
                trigger_context=ctx.get("trigger_context"),
                forced_exits=ctx.get("forced_exits"),
            )
            risk = build_risk_report(
                snapshot,
                max_position_pct=MAX_POSITION_PCT * 100,
                max_gross_short_pct=MAX_GROSS_SHORT_PCT,
            )
            return brief, risk
        except Exception as exc:  # noqa: BLE001 — never fail a cycle over context
            logger.warning("Could not build ticker brief for %s: %s", ticker, exc)
            return "", ""

    def _build_ticker_brief(
        self,
        ticker: str,
        trade_date: str,
        past_context: str,
        instrument_context: str,
        snapshot: dict,
        current_prices: Dict[str, float],
        trigger_context: Optional[Dict[str, str]] = None,
        forced_exits: Optional[List[ForcedExit]] = None,
    ) -> str:
        """Assemble everything the desk knows about *ticker* into one block.

        This is the crossing point where portfolio reality finally reaches the
        agent graph. Before it existed the graph could not see what the fund
        held, why the cycle fired, or that a stop had just tripped, so the
        portfolio manager could rate a maxed-out position "Buy" and an agent
        could propose re-entering a ticker it was stopped out of minutes ago.

        Fails open: any part that cannot be built is simply omitted, because a
        missing context section is far better than a failed cycle.
        """
        position = self._position_state(ticker, snapshot, current_prices)

        market = None
        try:
            from tradingagents.dataflows.market_data_validator import (
                compute_market_snapshot,
            )

            market = MarketSnapshot.from_dict(
                compute_market_snapshot(
                    ticker, trade_date, stop_atr_multiple=SWING_STOP_ATR_MULTIPLE
                )
            )
        except Exception as exc:  # noqa: BLE001 — context is best-effort
            logger.debug("No verified price structure for %s: %s", ticker, exc)

        total = snapshot.get("total_value") or 0.0
        cash = snapshot.get("cash") or 0.0
        gross = (
            sum(
                p.get("market_value") or 0.0
                for p in snapshot.get("positions", {}).values()
            )
            + (snapshot.get("total_short_liability") or 0.0)
        )
        policy = FundPolicy(
            holding_horizon=HOLDING_HORIZON,
            max_position_pct=MAX_POSITION_PCT * 100,
            cash_pct=(cash / total * 100) if total > 0 else None,
            gross_exposure_pct=(gross / total * 100) if total > 0 else None,
            open_position_count=(
                len(snapshot.get("positions", {}))
                + len(snapshot.get("short_positions", {}))
            ),
        )

        exits = [
            f"{e.action.upper()} at ${e.price:,.4f} — {e.reason.replace('_', ' ')}"
            for e in (forced_exits or [])
            if e.ticker == ticker
        ]

        return TickerBrief(
            ticker=ticker,
            trade_date=trade_date,
            instrument_context=instrument_context,
            cycle_reason=(trigger_context or {}).get(
                ticker, "Scheduled baseline cycle — no specific trigger."
            ),
            snapshot=market,
            position=position,
            policy=policy,
            recent_exits=exits,
            past_context=past_context,
        ).render()

    @staticmethod
    def _position_state(
        ticker: str,
        snapshot: dict,
        current_prices: Dict[str, float],
    ) -> Optional[PositionState]:
        """Describe the open position in *ticker*, long or short, or None."""
        total = snapshot.get("total_value") or 0.0

        def _days_held(entry_date: Optional[str]) -> Optional[int]:
            if not entry_date:
                return None
            try:
                entry = datetime.fromisoformat(str(entry_date).replace("Z", "+00:00"))
            except ValueError:
                return None
            if entry.tzinfo is None:
                entry = entry.replace(tzinfo=timezone.utc)
            return max(0, (datetime.now(timezone.utc) - entry).days)

        long_pos = snapshot.get("positions", {}).get(ticker)
        if long_pos:
            plan = long_pos.get("plan") or {}
            mv = long_pos.get("market_value") or 0.0
            return PositionState(
                side="long",
                shares=long_pos["shares"],
                entry_price=long_pos["avg_cost"],
                current_price=long_pos.get("current_price")
                or current_prices.get(ticker),
                unrealized_pct=long_pos.get("unrealized_pct"),
                pct_of_portfolio=(mv / total * 100) if total > 0 else None,
                stop_loss=plan.get("stop_loss"),
                take_profit=plan.get("take_profit"),
                days_held=_days_held(long_pos.get("entry_date")),
                entry_reason=plan.get("entry_reason", ""),
                rating_at_entry=plan.get("rating_at_entry", ""),
                invalidation_conditions=list(
                    plan.get("invalidation_conditions") or []
                ),
            )

        short_pos = snapshot.get("short_positions", {}).get(ticker)
        if short_pos:
            plan = short_pos.get("plan") or {}
            liability = short_pos.get("liability") or 0.0
            return PositionState(
                side="short",
                shares=short_pos["shares"],
                entry_price=short_pos["entry_price"],
                current_price=short_pos.get("current_price")
                or current_prices.get(ticker),
                unrealized_pct=short_pos.get("unrealized_pct"),
                pct_of_portfolio=(liability / total * 100) if total > 0 else None,
                stop_loss=plan.get("stop_loss"),
                take_profit=plan.get("take_profit"),
                days_held=_days_held(short_pos.get("entry_date")),
                entry_reason=plan.get("entry_reason", ""),
                rating_at_entry=plan.get("rating_at_entry", ""),
                invalidation_conditions=list(
                    plan.get("invalidation_conditions") or []
                ),
            )

        return None

    def run_position_review(self) -> List[str]:
        """Check open positions against the conditions registered at entry.

        The cheap between-baseline loop: one LLM call per open position rather
        than the full analyst stack. Closes a position only when a registered
        invalidation condition has actually fired, and the citation still has
        to pass ``match_invalidation``, so this loop cannot manufacture grounds
        for an exit that were never written down.

        Returns a human-readable line per position closed.
        """
        from hedge_fund.position_review import review_open_positions

        snapshot = self.portfolio.snapshot()
        if not snapshot.get("positions") and not snapshot.get("short_positions"):
            return []

        outcomes = review_open_positions(
            self.manager._llm,
            snapshot.get("positions", {}),
            snapshot.get("short_positions", {}),
        )

        closed: List[str] = []
        for outcome in outcomes:
            if not outcome.should_exit:
                logger.debug(
                    "Position review %s: holding — %s", outcome.ticker, outcome.reasoning
                )
                continue
            price = self.portfolio.get_price(outcome.ticker)
            if price is None:
                logger.warning(
                    "Invalidation fired for %s but no price available — holding.",
                    outcome.ticker,
                )
                continue
            # forced=True bypasses the plan's protection, which is correct
            # here: the position IS protected, and a fired invalidation
            # condition is exactly the sanctioned reason to override it.
            reason = f"invalidation: {outcome.condition}"
            ok = (
                self.portfolio.sell(
                    outcome.ticker, price, forced=True, exit_reason=reason
                )
                if outcome.side == "long"
                else self.portfolio.cover(
                    outcome.ticker, price, forced=True, exit_reason=reason
                )
            )
            if ok:
                line = (
                    f"{'SELL' if outcome.side == 'long' else 'COVER'} "
                    f"{outcome.ticker} @ ${price:,.4f} — invalidation fired: "
                    f"{outcome.condition}"
                )
                logger.info("POSITION REVIEW EXIT %s", line)
                self._block_reentry([outcome.ticker])
                closed.append(line)

        return closed

    def _block_reentry(self, tickers: List[str]) -> None:
        """Block buy/short on *tickers* until the monitor cooldown elapses."""
        if not tickers:
            return
        until = datetime.now(timezone.utc) + timedelta(
            minutes=MONITOR_TRIGGER_COOLDOWN_MINUTES
        )
        for ticker in tickers:
            self._reentry_blocked_until[ticker] = until

    def _active_reentry_blocked(self) -> Set[str]:
        now = datetime.now(timezone.utc)
        active = {
            ticker
            for ticker, until in self._reentry_blocked_until.items()
            if until > now
        }
        # Drop expired entries
        self._reentry_blocked_until = {
            t: u for t, u in self._reentry_blocked_until.items() if u > now
        }
        return active

    def _record_monitor_exits(self, exits: List[ForcedExit]) -> None:
        """Persist monitor-only exits for the next cycle audit + re-entry block."""
        if not exits:
            return
        self._pending_monitor_exits.extend(exits)
        self._block_reentry([e.ticker for e in exits])
        path = HF_HOME / "monitor_exits.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for exit_ in exits:
                fh.write(json.dumps({
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "ticker": exit_.ticker,
                    "side": exit_.side,
                    "action": exit_.action,
                    "price": exit_.price,
                    "reason": exit_.reason,
                    "plan": exit_.plan.to_dict() if exit_.plan else None,
                }) + "\n")

    def _monitor_check(self) -> List[Trigger]:
        """Enforce stop/take-profit exits, then evaluate monitor triggers."""
        from hedge_fund.monitor import fetch_market_snapshots

        tickers = list(dict.fromkeys(
            self.effective_tickers
            + list(self.portfolio.positions)
            + list(self.portfolio.short_positions)
        ))
        snapshots = fetch_market_snapshots(tickers)
        prices = {ticker: snap.price for ticker, snap in snapshots.items() if snap.price}
        missing = [t for t in tickers if t not in prices]
        if missing:
            prices.update(self.portfolio.get_prices(missing))

        forced_exits = self.portfolio.enforce_exits(prices=prices)
        for exit_ in forced_exits:
            logger.info(
                "FORCED EXIT (monitor) %s %s @ $%.4f — %s",
                exit_.action.upper(),
                exit_.ticker,
                exit_.price,
                exit_.reason,
            )
        self._record_monitor_exits(forced_exits)

        positions: Dict[str, dict] = {
            ticker: {"avg_cost": pos.avg_cost}
            for ticker, pos in self.portfolio.positions.items()
        }
        positions.update({
            ticker: {"entry_price": pos.entry_price}
            for ticker, pos in self.portfolio.short_positions.items()
        })
        return self.monitor.check(tickers, positions=positions, snapshots=snapshots)

    def _run_ticker_streamed(
        self,
        ta: TradingAgentsGraph,
        ticker: str,
        trade_date: str,
        asset_type: str,
        display: "HedgeFundDisplay",
        stats_handler: Any,
        brief_ctx: Optional[dict] = None,
    ) -> Tuple[dict, str]:
        """Stream one ticker's LangGraph run and feed updates to the display.

        Replicates the essential side effects of ``TradingAgentsGraph.propagate()``
        (memory log, state file) but uses ``graph.stream()`` so the display
        receives live chunk updates instead of blocking until completion.
        """
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        ta.ticker = ticker
        with self._memory_lock:
            ta._resolve_pending_entries(ticker)
            past_context = ta.memory_log.get_past_context(ticker)
        instrument_context = ta.resolve_instrument_context(ticker, asset_type)
        _brief, _risk = self._brief_for(
            ticker, trade_date, past_context, instrument_context, brief_ctx
        )
        init_state = ta.propagator.create_initial_state(
            ticker,
            trade_date,
            asset_type=asset_type,
            past_context=past_context,
            instrument_context=instrument_context,
            ticker_brief=_brief,
            risk_report=_risk,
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
                "market_report", "sentiment_report", "catalyst_report",
                "draft_decision", "red_team_critique",
                "news_report", "fundamentals_report", "investment_plan",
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
        ta._log_state(trade_date, final_state, ticker=ticker)
        with self._memory_lock:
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
        signals: Optional[Dict[str, dict]] = None,
        reentry_blocked: Optional[set] = None,
    ) -> List[OrderResult]:
        """Execute the manager's orders on the paper portfolio."""
        order_results: List[OrderResult] = []
        signals = signals or {}
        blocked = reentry_blocked or set()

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

            if (
                order.action in ("buy", "short")
                and order.ticker in blocked
            ):
                reason = (
                    f"Re-entry blocked — {order.ticker} was force-exited "
                    f"earlier this cycle (stop/take-profit cooldown)."
                )
                logger.info("Skipping %s %s: %s", order.action, order.ticker, reason)
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action=order.action,
                        reasoning=reason,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=price,
                        shares=None,
                        value=None,
                        executed=False,
                        error="Re-entry blocked after forced exit",
                    )
                )
                if display:
                    display.add_message("Order", f"✗ {order.action.upper()} {order.ticker} blocked (same-cycle exit)")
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
                sig = signals.get(order.ticker, {})
                plan = build_position_plan(
                    ticker=order.ticker,
                    side="long",
                    entry_price=price,
                    rating=sig.get("rating", "Hold"),
                    trader_plan=sig.get("trader_plan", ""),
                    thesis=sig.get("thesis", ""),
                    entry_reason=order.reasoning,
                )
                filled = self.portfolio.buy(order.ticker, shares, price, plan=plan)
                ok = filled is not None
                val = (filled * price) if ok else None
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="buy",
                        reasoning=order.reasoning,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=price,
                        shares=filled,
                        value=val,
                        executed=ok,
                        error=None if ok else "Buy rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    shown = val if val is not None else shares * price
                    display.add_message(
                        "Order",
                        f"{status} BUY {order.ticker} ${shown:,.2f} @ ${price:.4f}",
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
                sig = signals.get(order.ticker, {})
                plan = build_position_plan(
                    ticker=order.ticker,
                    side="short",
                    entry_price=price,
                    rating=sig.get("rating", "Hold"),
                    trader_plan=sig.get("trader_plan", ""),
                    thesis=sig.get("thesis", ""),
                    entry_reason=order.reasoning,
                )
                filled = self.portfolio.short(
                    order.ticker, shares, price, plan=plan, prices=current_prices,
                )
                ok = filled is not None
                val = (filled * price) if ok else None
                order_results.append(
                    OrderResult(
                        ticker=order.ticker,
                        action="short",
                        reasoning=order.reasoning,
                        pct_of_portfolio=order.pct_of_portfolio,
                        price=price,
                        shares=filled,
                        value=val,
                        executed=ok,
                        error=None if ok else "Short rejected",
                    )
                )
                if display:
                    status = "✓" if ok else "✗"
                    shown = val if val is not None else shares * price
                    display.add_message(
                        "Order",
                        f"{status} SHORT {order.ticker} ${shown:,.2f} @ ${price:.4f}",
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
                lambda **kwargs: self.run_cycle(show_ui=False, **kwargs),
                run_once=run_once,
                crypto_24_7=self.crypto_24_7,
                monitor_fn=self._monitor_check,
            )

    def _start_with_live_display(self, run_once: bool = False) -> None:
        """Run the scheduler with ONE persistent Rich Live display for the whole session.

        Ticks every ``MONITOR_INTERVAL_MINUTES``: runs a baseline full-watchlist
        cycle every ``CYCLE_INTERVAL_MINUTES``, and trigger-driven cycles for
        individual tickers in between when the monitor fires.
        """
        import hedge_fund.scheduler as sched
        from hedge_fund.display import HedgeFundDisplay
        from zoneinfo import ZoneInfo

        TZ = ZoneInfo("America/Los_Angeles")
        sched.reset()
        sched.setup_signals()

        from hedge_fund.config import (
            CYCLE_INTERVAL_MINUTES,
            MARKET_CLOSE_HOUR,
            MARKET_OPEN_HOUR,
            MONITOR_INTERVAL_MINUTES,
        )
        if self.crypto_24_7:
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

        tickers = list(self.effective_tickers)
        trade_date = datetime.now(TZ).strftime("%Y-%m-%d")
        portfolio_snap = self.portfolio.snapshot()
        last_baseline: Optional[datetime] = None
        last_review: Optional[datetime] = None

        with HedgeFundDisplay(tickers, trade_date, portfolio_snap) as display:
            while not sched.is_shutdown_requested():
                now = sched.now_local()
                crypto_24_7 = is_crypto_only_watchlist(list(self.effective_tickers))

                if not sched.is_market_open(now, crypto_24_7=crypto_24_7):
                    next_run = sched.next_cycle_time(crypto_24_7=crypto_24_7)
                    logger.info(
                        "Market closed. Next cycle at %s (in %d min).",
                        next_run.strftime("%H:%M %Z"),
                        int((next_run - sched.now_local()).total_seconds() / 60),
                    )
                    display.set_waiting(next_run)
                    sched._sleep_until(next_run)
                    if run_once:
                        break
                    continue

                baseline = sched.is_baseline_due(last_baseline, now)
                trigger_context: Optional[Dict[str, str]] = None
                if not baseline:
                    try:
                        triggers = self._monitor_check()
                    except Exception as exc:
                        logger.error("Monitor check failed: %s", exc, exc_info=True)
                        triggers = []
                    if triggers:
                        trigger_context = {t.ticker: t.reason for t in triggers}

                    # Between baselines, check open positions against the
                    # conditions registered at entry. One call per position,
                    # far cheaper than a full cycle, and the only thing that
                    # can change the book without new market structure.
                    if sched.is_position_review_due(last_review, now):
                        try:
                            for line in self.run_position_review():
                                display.add_message("Exit", line)
                        except Exception as exc:
                            logger.error(
                                "Position review failed: %s", exc, exc_info=True
                            )
                        last_review = now

                if baseline or trigger_context:
                    trade_date = now.strftime("%Y-%m-%d")
                    run_tickers = (
                        list(trigger_context) if trigger_context
                        else list(self.effective_tickers)
                    )
                    portfolio_snap = self.portfolio.snapshot()
                    display.reset_for_cycle(run_tickers, trade_date, portfolio_snap)

                    logger.info("━" * 72)
                    logger.info(
                        "CYCLE START  %s  |  %s  |  tickers: %s",
                        now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        "baseline" if baseline else "trigger",
                        ", ".join(run_tickers),
                    )
                    try:
                        result = self.run_cycle(
                            trade_date=trade_date,
                            tickers=run_tickers,
                            trigger_context=trigger_context,
                            _display=display,
                        )
                        self._log_cycle_summary(result)
                    except Exception as exc:
                        logger.error("Cycle error: %s", exc, exc_info=True)
                        display.add_message("Error", f"Cycle failed: {exc}")
                    if baseline:
                        last_baseline = now
                    logger.info("━" * 72)

                if sched.is_shutdown_requested() or run_once:
                    break

                next_run = sched.next_monitor_time(crypto_24_7=crypto_24_7)
                display.set_waiting(next_run)
                sched._sleep_until(next_run)

        logger.info("Hedge Fund Manager stopped.")

    def _log_cycle_summary(self, result: CycleResult) -> None:
        """Write a condensed cycle outcome to the log file."""
        after = result.portfolio_after
        signals_str = "  ".join(f"{s.ticker}→{s.rating}" for s in result.signals)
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
        logger.info("Manager      outlook: %s", result.manager_market_outlook or "—")
        logger.info("Manager      thesis: %s", (result.manager_thesis or "—")[:300])
        logger.info("Orders       %s", orders_str)
        logger.info(
            "Portfolio    total=$%.2f  cash=$%.2f  realized P&L=$%.2f",
            after.get("total_value", 0),
            after.get("cash", 0),
            after.get("realized_pnl", 0),
        )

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
        - The most recent persisted cycle contained a Buy/Sell/Short/Cover order.
        - Any ticker has moved >= PRICE_MOVE_THRESHOLD_PCT since the last cycle.
        """
        from hedge_fund.config import PRICE_MOVE_THRESHOLD_PCT

        # 1. Last cycle had an entry/exit order (long or short)
        last = self._load_last_cycle()
        if last:
            for order in last.get("orders", []):
                if order.get("action", "").lower() in ("buy", "sell", "short", "cover"):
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

        Only the deep-thinking nodes (Research Manager, Portfolio Manager) and
        the Hedge Fund Manager are upgraded to the reasoning model in active
        regime — analysts, debaters, and the trader always stay on the fast
        model so an active market doesn't quadruple cycle latency.

        Args:
            tier: ``'active'`` → deepseek-reasoner for deep nodes,
                ``'quiet'`` → deepseek-v4-flash everywhere.
        """
        from hedge_fund.config import ACTIVE_THINK_LLM, QUIET_THINK_LLM

        deep_model = ACTIVE_THINK_LLM if tier == "active" else QUIET_THINK_LLM
        self._ta_config["deep_think_llm"] = deep_model
        self._ta_config["quick_think_llm"] = QUIET_THINK_LLM
        self.manager.update_model(deep_model, self._ta_config)
        logger.info(
            "Model tier: %s → deep=%s quick=%s",
            tier, deep_model, QUIET_THINK_LLM,
        )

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
        ]
        if result.trigger_reasons:
            lines.append(
                "**Monitor triggers**: "
                + "; ".join(
                    f"{t}: {r}" for t, r in result.trigger_reasons.items()
                )
            )
        lines += [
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
                ("Catalyst Analyst", sig.catalyst_report),
                ("Fundamentals Analyst", sig.fundamentals_report),
                ("Sentiment Analyst", sig.sentiment_report),
                ("News Analyst", sig.news_report),
                ("Instrument PM — Draft Decision", sig.draft_decision),
                ("Red Team — Critique", sig.red_team_critique),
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

        # ── Forced exits (stop / take-profit) ─────────────────────────
        if result.forced_exits:
            lines += [
                "## Forced Exits",
                "",
                "| Action | Ticker | Price | Reason |",
                "|--------|--------|-------|--------|",
            ]
            for exit_ in result.forced_exits:
                lines.append(
                    f"| {exit_.action.upper()} | {exit_.ticker} | "
                    f"${exit_.price:,.4f} | {exit_.reason} |"
                )
            lines.append("")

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
