"""LLM-powered Hedge Fund Manager agent.

Receives a portfolio snapshot and all per-ticker TradingAgents signals, then
calls an LLM once with structured output to produce a list of buy / sell / hold
orders for the current cycle.
"""

import logging
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from hedge_fund.config import MAX_POSITION_PCT

logger = logging.getLogger(__name__)

# Human-readable sentiment label for each TradingAgents rating
_RATING_SENTIMENT: Dict[str, str] = {
    "Buy": "strongly bullish",
    "Overweight": "mildly bullish",
    "Hold": "neutral",
    "Underweight": "mildly bearish",
    "Sell": "strongly bearish",
}


# ------------------------------------------------------------------
# Pydantic output schema
# ------------------------------------------------------------------


class Order(BaseModel):
    ticker: str = Field(description="The ticker symbol (e.g. AAPL, BTC-USD)")
    action: Literal["buy", "sell", "short", "cover", "hold"] = Field(
        description=(
            "Trade action: "
            "'buy' = open/add long position; "
            "'sell' = close long position; "
            "'short' = open short (profit if price falls); "
            "'cover' = close short position; "
            "'hold' = do nothing"
        )
    )
    pct_of_portfolio: Optional[float] = Field(
        default=None,
        description=(
            "Required for 'buy' and 'short': percentage of total portfolio value to allocate "
            f"(e.g. 10 = 10%). Must be between 1 and {MAX_POSITION_PCT * 100:.0f}."
        ),
    )
    reasoning: str = Field(
        description="Brief reasoning for this order (1-2 sentences)"
    )


class ManagerDecision(BaseModel):
    orders: List[Order] = Field(
        description="One order per ticker in the watchlist"
    )
    overall_thesis: str = Field(
        description="High-level portfolio strategy for this cycle (2-3 sentences)"
    )
    market_outlook: str = Field(
        description="Brief assessment of current market conditions (1-2 sentences)"
    )


# ------------------------------------------------------------------
# Manager agent
# ------------------------------------------------------------------


class HedgeFundManager:
    """LLM agent that synthesizes TradingAgents signals into portfolio orders.

    Uses ``with_structured_output`` so the model returns a validated
    ``ManagerDecision`` directly — no JSON parsing required.

    Risk rules are enforced as a post-processing step regardless of what the
    LLM returns:
      - Buys are capped at ``MAX_POSITION_PCT`` (including existing exposure).
      - Sells are silently converted to hold when no position exists.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = config or DEFAULT_CONFIG.copy()
        provider = cfg.get("llm_provider", "openai")
        model = cfg.get("quick_think_llm", "gpt-5.4-mini")
        base_url = cfg.get("backend_url")

        kwargs: dict = {}
        temperature = cfg.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = float(temperature)

        client = create_llm_client(
            provider=provider, model=model, base_url=base_url, **kwargs
        )
        self._llm = client.get_llm()
        logger.info(
            "HedgeFundManager initialised — provider: %s, model: %s", provider, model
        )

    def update_model(self, model: str, config: Optional[dict] = None) -> None:
        """Swap the underlying LLM to *model* without restarting the session.

        Called by HedgeFundSession before each cycle when the market-regime
        detector selects a different model tier.
        """
        cfg = config or DEFAULT_CONFIG.copy()
        provider = cfg.get("llm_provider", "openai")
        base_url = cfg.get("backend_url")

        kwargs: dict = {}
        temperature = cfg.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = float(temperature)

        client = create_llm_client(
            provider=provider, model=model, base_url=base_url, **kwargs
        )
        self._llm = client.get_llm()
        logger.info("HedgeFundManager model updated → %s", model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(
        self,
        portfolio_snapshot: dict,
        signals: Dict[str, dict],
        trade_date: str,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> ManagerDecision:
        """Return a ``ManagerDecision`` for the current cycle.

        Args:
            portfolio_snapshot: Output of ``Portfolio.snapshot()``.
            signals: ``{ticker: {"rating": str, "thesis": str}}`` keyed by
                every ticker on the watchlist (including those that failed analysis).
            trade_date: Today's date as ``YYYY-MM-DD``.
            current_prices: Latest market prices keyed by watchlist ticker.

        Returns:
            ``ManagerDecision`` with risk rules already applied.
        """
        prompt = self._build_prompt(
            portfolio_snapshot, signals, trade_date, current_prices=current_prices
        )
        try:
            structured_llm = self._llm.with_structured_output(ManagerDecision)
            decision: ManagerDecision = structured_llm.invoke(prompt)
            return self._apply_risk_rules(decision, portfolio_snapshot)
        except Exception as exc:
            logger.error(
                "Manager LLM call failed (%s) — defaulting to hold all positions", exc
            )
            return ManagerDecision(
                orders=[
                    Order(
                        ticker=t,
                        action="hold",
                        reasoning="LLM call failed — holding as a precaution.",
                    )
                    for t in signals
                ],
                overall_thesis="Unable to generate analysis due to LLM error.",
                market_outlook="Unknown — analysis unavailable this cycle.",
            )

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _clip(text: str, limit: int) -> str:
        """Trim *text* to *limit* characters, appending '…' if truncated."""
        text = (text or "").strip()
        return text[:limit] + "…" if len(text) > limit else text

    @staticmethod
    def _format_price(price: Optional[float]) -> str:
        if price is None:
            return "N/A"
        if price >= 1000:
            return f"${price:,.2f}"
        if price >= 1:
            return f"${price:.2f}"
        return f"${price:.4f}"

    def _build_prompt(
        self,
        snapshot: dict,
        signals: dict,
        trade_date: str,
        *,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> str:
        total = snapshot["total_value"]
        cash = snapshot["cash"]
        cash_pct = (cash / total * 100) if total > 0 else 100.0
        max_pct = MAX_POSITION_PCT * 100

        lines = [
            f"You are a hedge fund portfolio manager making trading decisions for {trade_date}.",
            "You trade long AND short — you can profit whether prices rise or fall.",
            "Your goal is to grow the portfolio value over time while managing risk prudently.",
            "",
            "## Current Portfolio",
            f"- Total Value:    ${total:,.2f}",
            f"- Cash Available: ${cash:,.2f} ({cash_pct:.1f}% of portfolio)",
            f"- Realized P&L:   ${snapshot['realized_pnl']:+,.2f}",
            "",
            "### Open Long Positions",
        ]

        if snapshot.get("positions"):
            for ticker, pos in snapshot["positions"].items():
                mv = pos.get("market_value") or 0.0
                pos_pct = (mv / total * 100) if total > 0 else 0.0
                unr = pos.get("unrealized_pnl")
                unr_pct = pos.get("unrealized_pct")
                unr_str = (
                    f"${unr:+,.2f} ({unr_pct:+.1f}%)"
                    if unr is not None
                    else "N/A"
                )
                lines.append(
                    f"  {ticker} [LONG]: {pos['shares']:.6f} shares | "
                    f"Avg cost ${pos['avg_cost']:.4f} | "
                    f"Price ${pos.get('current_price', 'N/A')} | "
                    f"Value ${mv:,.2f} ({pos_pct:.1f}%) | "
                    f"Unrealized P&L {unr_str}"
                )
        else:
            lines.append("  (no open long positions)")

        lines += ["", "### Open Short Positions"]

        if snapshot.get("short_positions"):
            for ticker, pos in snapshot["short_positions"].items():
                liability = pos.get("liability") or 0.0
                pos_pct = (liability / total * 100) if total > 0 else 0.0
                unr = pos.get("unrealized_pnl")
                unr_pct = pos.get("unrealized_pct")
                unr_str = (
                    f"${unr:+,.2f} ({unr_pct:+.1f}%)"
                    if unr is not None
                    else "N/A"
                )
                lines.append(
                    f"  {ticker} [SHORT]: {pos['shares']:.6f} shares | "
                    f"Entry ${pos['entry_price']:.4f} | "
                    f"Price ${pos.get('current_price', 'N/A')} | "
                    f"Cover cost ${liability:,.2f} ({pos_pct:.1f}%) | "
                    f"Unrealized P&L {unr_str}"
                )
        else:
            lines.append("  (no open short positions)")

        prices = current_prices or {}
        if prices:
            lines += ["", "### Watchlist Market Prices (as of this cycle)"]
            for ticker in signals:
                lines.append(
                    f"  {ticker}: {self._format_price(prices.get(ticker))}"
                )

        lines += [
            "",
            "## TradingAgents Full Multi-Agent Analysis",
            "Each ticker has been analysed by a pipeline of specialised agents.",
            "The layers are shown below from raw analyst reports up to the final",
            "Portfolio Manager decision. Treat the FINAL DECISION as the primary",
            "signal — but use the underlying reports to form your own independent view.",
            "",
        ]

        for ticker, signal in signals.items():
            rating = signal.get("rating", "Hold")
            sentiment = _RATING_SENTIMENT.get(rating, "neutral")
            is_long = ticker in snapshot.get("positions", {})
            is_short = ticker in snapshot.get("short_positions", {})
            if is_long:
                holding_tag = "  ★ LONG POSITION OPEN"
            elif is_short:
                holding_tag = "  ★ SHORT POSITION OPEN"
            else:
                holding_tag = ""

            price = prices.get(ticker)
            lines += [
                f"### {ticker}{holding_tag}",
                f"**Current Price**: {self._format_price(price)}",
                f"**Overall Rating**: {rating} ({sentiment})",
                "",
            ]

            # ── Layer 1: Individual analyst reports ──────────────────────
            lines.append("#### Layer 1 — Analyst Reports")
            for label, key in (
                ("Market / Technical", "market_report"),
                ("Fundamentals", "fundamentals_report"),
                ("Sentiment", "sentiment_report"),
                ("News", "news_report"),
            ):
                content = self._clip(signal.get(key, ""), 400)
                if content:
                    lines += [f"**{label}**: {content}", ""]

            # ── Layer 2: Research Manager's investment plan ───────────────
            plan = self._clip(signal.get("investment_plan", ""), 600)
            if plan:
                lines += [
                    "#### Layer 2 — Research Manager's Investment Plan",
                    plan, "",
                ]

            # ── Layer 3: Trader's proposal ────────────────────────────────
            trader = self._clip(signal.get("trader_plan", ""), 500)
            if trader:
                lines += [
                    "#### Layer 3 — Trader's Proposal",
                    trader, "",
                ]

            # ── Layer 4: Portfolio Manager final decision (highest weight) ─
            thesis = self._clip(signal.get("thesis", ""), 1200)
            lines += [
                "#### ★ FINAL DECISION — Portfolio Manager (HIGHEST WEIGHT)",
                thesis if thesis else "(unavailable)",
                "",
            ]

        lines += [
            "## Your Task",
            "",
            "For EVERY ticker listed above, choose ONE action: buy / sell / short / cover / hold.",
            "Reason over ALL layers, not just the final decision.",
            "",
            "Action definitions:",
            "  buy    — open or add to a LONG position (profit when price rises)",
            "  sell   — close an existing LONG position",
            "  short  — open a SHORT position (profit when price falls)",
            "  cover  — close an existing SHORT position",
            "  hold   — do nothing this cycle",
            "",
            "Hard constraints (enforced after your response):",
            f"  - Maximum single-position size: {max_pct:.0f}% of total portfolio",
            f"  - Available cash: ${cash:,.2f}",
            "  - Cannot 'sell' a ticker you don't hold long",
            "  - Cannot 'cover' a ticker you don't hold short",
            "  - For 'buy' AND 'short' you MUST specify pct_of_portfolio "
            f"(integer 1–{max_pct:.0f})",
            "  - Cannot hold both a long AND a short on the same ticker simultaneously",
            "",
            "Guidelines:",
            "  - Buy/Overweight signal → buy if not already positioned",
            "  - Sell/Underweight signal → sell if long; OR open short if flat (bearish conviction)",
            "  - Strong Sell signal + no long position → short to profit from the downside",
            "  - Hold signal → hold existing position, or stay flat if none",
            "  - Cover a short when signal turns bullish or price reaches your target",
            "  - Be decisive — a flat portfolio on a strong Sell signal is a missed opportunity",
        ]

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Risk enforcement
    # ------------------------------------------------------------------

    def _apply_risk_rules(
        self, decision: ManagerDecision, snapshot: dict
    ) -> ManagerDecision:
        """Apply hard risk limits regardless of what the LLM returned."""
        total = snapshot["total_value"]
        long_positions = snapshot.get("positions", {})
        short_positions = snapshot.get("short_positions", {})
        max_pct = MAX_POSITION_PCT * 100

        clean_orders: List[Order] = []
        for order in decision.orders:

            if order.action == "buy":
                if order.pct_of_portfolio is None:
                    order.pct_of_portfolio = 10.0
                # Cannot buy if a short is open on the same ticker
                if order.ticker in short_positions:
                    order.action = "hold"
                    order.reasoning = (
                        f"Short position open on {order.ticker} — cover first before buying."
                    )
                else:
                    existing_pct = 0.0
                    if order.ticker in long_positions:
                        mv = long_positions[order.ticker].get("market_value") or 0.0
                        existing_pct = (mv / total * 100) if total > 0 else 0.0
                    headroom = max_pct - existing_pct
                    if headroom <= 0:
                        order.action = "hold"
                        order.reasoning = (
                            f"Long position already at max size ({existing_pct:.1f}%) — hold."
                        )
                    else:
                        order.pct_of_portfolio = min(order.pct_of_portfolio, headroom)

            elif order.action == "sell":
                if order.ticker not in long_positions:
                    order.action = "hold"
                    order.reasoning = (
                        f"No open long position in {order.ticker} — converted to hold."
                    )

            elif order.action == "short":
                if order.pct_of_portfolio is None:
                    order.pct_of_portfolio = 10.0
                # Cannot short if a long is open on the same ticker
                if order.ticker in long_positions:
                    order.action = "hold"
                    order.reasoning = (
                        f"Long position open on {order.ticker} — sell first before shorting."
                    )
                else:
                    existing_pct = 0.0
                    if order.ticker in short_positions:
                        liability = short_positions[order.ticker].get("liability") or 0.0
                        existing_pct = (liability / total * 100) if total > 0 else 0.0
                    headroom = max_pct - existing_pct
                    if headroom <= 0:
                        order.action = "hold"
                        order.reasoning = (
                            f"Short position already at max size ({existing_pct:.1f}%) — hold."
                        )
                    else:
                        order.pct_of_portfolio = min(order.pct_of_portfolio, headroom)

            elif order.action == "cover":
                if order.ticker not in short_positions:
                    order.action = "hold"
                    order.reasoning = (
                        f"No open short position in {order.ticker} — converted to hold."
                    )

            clean_orders.append(order)

        decision.orders = clean_orders
        return decision
