"""Rich Live display for the Hedge Fund Manager.

Mirrors the style of the existing TradingAgents CLI (cli/main.py) but adapted
for multi-ticker cycles: a ticker-progress table on the left, messages feed on
the right, a live report section in the middle, and a stats footer.

Usage (managed inside session.py):
    with HedgeFundDisplay(tickers, trade_date, portfolio_snapshot) as display:
        display.set_ticker_analyzing("AAPL")
        display.add_message("System", "Starting analysis…")
        display.update_report("market_report", "## Market Analysis\\n…")
        display.set_ticker_done("AAPL", "Buy")
        ...
"""

import threading
import time
import math
from collections import deque
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rich import box
from rich.markup import escape as markup_escape
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

console = Console()

# Rating → (rich style, display label)
_RATING_STYLE: Dict[str, Tuple[str, str]] = {
    "Buy":         ("bold green",    "✦ Buy"),
    "Overweight":  ("green",         "▲ Overweight"),
    "Hold":        ("yellow",        "▬ Hold"),
    "Underweight": ("dark_orange",   "▼ Underweight"),
    "Sell":        ("bold red",      "✖ Sell"),
    "error":       ("dim red",       "⚠ Error"),
}

_SECTION_TITLES: Dict[str, str] = {
    "market_report":          "Market Analysis",
    "sentiment_report":       "Sentiment Analysis",
    "catalyst_report":        "Catalyst Analysis",
    "draft_decision":         "Instrument PM — Draft",
    "red_team_critique":      "Red Team Critique",
    "news_report":            "News Analysis",
    "fundamentals_report":    "Fundamentals Analysis",
    "investment_plan":        "Research Team Decision",
    "trader_investment_plan": "Trading Plan",
    "final_trade_decision":   "Portfolio Decision",
}


class HedgeFundDisplay:
    """Rich Live display that shows multi-ticker progress, messages, and reports.

    Use as a context manager.  Mutation methods are thread-safe so parallel
    ticker workers can update progress without corrupting the Live render.
    """

    def __init__(
        self,
        tickers: List[str],
        trade_date: str,
        portfolio_before: dict,
    ) -> None:
        self._tickers = tickers
        self._trade_date = trade_date
        self._portfolio = portfolio_before
        self._start_time = time.monotonic()

        # Ticker status: None = pending/analysing, str = rating or "error"
        self._ticker_status: Dict[str, Optional[str]] = {t: None for t in tickers}
        self._analysing: Set[str] = set()
        self._current_ticker: Optional[str] = None
        self._phase = "Starting…"
        self._lock = threading.Lock()

        # Between-cycle countdown target (set by set_waiting())
        self._next_cycle_at: Optional[datetime] = None

        # Messages feed (same deque approach as cli/main.py)
        self._messages: deque = deque(maxlen=120)
        self._tool_calls: deque = deque(maxlen=120)

        # Current report section
        self._current_section: Optional[str] = None
        self._current_section_content: Optional[str] = None

        # Stats from StatsCallbackHandler
        self._stats: Dict[str, Any] = {
            "llm_calls": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0
        }

        self._live: Optional[Live] = None
        self._layout = self._build_layout()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "HedgeFundDisplay":
        self._live = Live(
            self._render(),
            console=console,
            refresh_per_second=4,
            screen=False,
            vertical_overflow="visible",
        )
        self._live.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._live:
            self._live.__exit__(*args)
            self._live = None

    # ------------------------------------------------------------------
    # Mutation API — call these from session.py
    # ------------------------------------------------------------------

    def _mutate(self, fn: Callable[[], None]) -> None:
        with self._lock:
            fn()
            self._refresh()

    def set_ticker_analyzing(self, ticker: str) -> None:
        """Mark a ticker as currently being analysed."""

        def _apply() -> None:
            self._current_ticker = ticker
            self._analysing.add(ticker)
            self._current_section = None
            self._current_section_content = None
            self._phase = f"Analysing {ticker}…"

        self._mutate(_apply)

    def set_tickers_analysing(self, tickers: List[str]) -> None:
        """Mark multiple tickers as in-flight (parallel analysis mode)."""

        def _apply() -> None:
            self._analysing = set(tickers)
            self._current_ticker = None
            self._current_section = None
            self._current_section_content = None
            n = len(tickers)
            self._phase = f"Analysing {n} ticker{'s' if n != 1 else ''}…"

        self._mutate(_apply)

    def set_ticker_done(self, ticker: str, rating: str) -> None:
        """Record the final TradingAgents rating for a ticker."""

        def _apply() -> None:
            self._ticker_status[ticker] = rating
            self._analysing.discard(ticker)

        self._mutate(_apply)

    def set_ticker_error(self, ticker: str, error: str = "") -> None:
        """Mark a ticker as failed."""

        def _apply() -> None:
            self._ticker_status[ticker] = "error"
            self._analysing.discard(ticker)
            if error:
                self._phase = f"Error on {ticker}: {error[:60]}"

        self._mutate(_apply)

    def add_message(self, msg_type: str, content: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._mutate(lambda: self._messages.append((ts, msg_type, str(content)[:300])))

    def add_tool_call(self, tool_name: str, args: dict) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        args_str = ", ".join(f"{k}={v}" for k, v in (args or {}).items())[:120]

        def _apply() -> None:
            self._tool_calls.append((ts, tool_name, args_str))

        self._mutate(_apply)

    def update_report(self, section_key: str, content: str) -> None:
        def _apply() -> None:
            self._current_section = section_key
            self._current_section_content = content

        self._mutate(_apply)

    def set_phase(self, phase: str) -> None:
        self._mutate(lambda: setattr(self, "_phase", phase))

    def update_portfolio(self, snapshot: dict) -> None:
        self._mutate(lambda: setattr(self, "_portfolio", snapshot))

    def update_stats(self, stats: dict) -> None:
        self._mutate(lambda: setattr(self, "_stats", stats))

    def set_manager_decision(self, thesis: str, market_outlook: str) -> None:
        """Show the hedge fund manager's decision in the report panel."""

        def _apply() -> None:
            self._current_section = "manager_decision"
            self._current_section_content = (
                f"**Market Outlook:** {market_outlook}\n\n"
                f"**Portfolio Thesis:** {thesis}"
            )
            self._phase = "Hedge Fund Manager deciding…"

        self._mutate(_apply)

    def set_orders_phase(self, orders_summary: str) -> None:
        """Transition to the order-execution phase."""

        def _apply() -> None:
            self._phase = "Executing orders…"
            self._current_section = "orders"
            self._current_section_content = orders_summary

        self._mutate(_apply)

    def reset_for_cycle(
        self,
        tickers: List[str],
        trade_date: str,
        portfolio: dict,
    ) -> None:
        """Reset all per-cycle state so the display is ready for a new cycle.

        Keeps the Live context alive — only clears messages, signals, and report.
        """

        def _apply() -> None:
            self._tickers = tickers
            self._trade_date = trade_date
            self._portfolio = portfolio
            self._start_time = time.monotonic()
            self._ticker_status = {t: None for t in tickers}
            self._analysing.clear()
            self._current_ticker = None
            self._phase = "Starting cycle…"
            self._next_cycle_at = None
            self._messages.clear()
            self._tool_calls.clear()
            self._current_section = None
            self._current_section_content = None
            self._stats = {
                "llm_calls": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0
            }

        self._mutate(_apply)

    def set_waiting(self, next_cycle_at: datetime) -> None:
        """Switch to between-cycle state with a live countdown in the header."""

        def _apply() -> None:
            self._next_cycle_at = next_cycle_at
            self._phase = f"Next cycle at {next_cycle_at.strftime('%H:%M %Z')}"

        self._mutate(_apply)

    def set_complete(self, cycle_result: Any) -> None:
        """Mark the cycle as done and show a final summary."""

        def _apply() -> None:
            self._phase = f"Cycle complete — {cycle_result.trade_date}"
            after = cycle_result.portfolio_after
            executed = [
                o for o in cycle_result.orders if o.executed and o.action != "hold"
            ]
            lines = [
                f"**Cycle {cycle_result.trade_date} complete** "
                f"({cycle_result.elapsed_seconds:.0f}s)\n",
                f"**Portfolio:** ${after['total_value']:,.2f}  |  "
                f"Cash: ${after['cash']:,.2f}  |  "
                f"Realized P&L: ${after['realized_pnl']:+,.2f}\n",
            ]
            if executed:
                lines.append("**Trades executed:**\n")
                for o in executed:
                    val = f"${o.value:,.2f}" if o.value else "n/a"
                    lines.append(
                        f"- **{o.action.upper()}** {o.ticker} {val} — {o.reasoning}"
                    )
            else:
                lines.append("_No trades executed this cycle._")
            self._current_section = "complete"
            self._current_section_content = "\n".join(lines)
            self._portfolio = after

        self._mutate(_apply)

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=4),
            Layout(name="main"),
            Layout(name="footer", size=3),
        )
        layout["main"].split_column(
            Layout(name="upper", ratio=3),
            Layout(name="analysis", ratio=5),
        )
        layout["upper"].split_row(
            Layout(name="tickers", ratio=2),
            Layout(name="messages", ratio=3),
        )
        return layout

    def _refresh(self) -> None:
        if self._live:
            try:
                self._live.update(self._render())
            except Exception:
                # Never let a Rich render glitch take down the trading loop.
                pass

    def _render(self) -> Layout:
        self._render_header()
        self._render_tickers()
        self._render_messages()
        self._render_analysis()
        self._render_footer()
        return self._layout

    # ------------------------------------------------------------------
    # Panel renderers
    # ------------------------------------------------------------------

    def _render_header(self) -> None:
        total = self._portfolio.get("total_value", 0.0)
        if not isinstance(total, (int, float)) or not math.isfinite(total):
            total = 0.0
        cash = self._portfolio.get("cash", 0.0)
        if not isinstance(cash, (int, float)) or not math.isfinite(cash):
            cash = 0.0
        n_long = len(self._portfolio.get("positions", {}))
        n_short = len(self._portfolio.get("short_positions", {}))
        n_pos = n_long + n_short
        realized = self._portfolio.get("realized_pnl", 0.0)
        pnl_color = "green" if realized >= 0 else "red"

        # Build the status/countdown suffix
        if self._next_cycle_at is not None:
            from zoneinfo import ZoneInfo
            remaining = (self._next_cycle_at - datetime.now(ZoneInfo("America/Los_Angeles"))).total_seconds()
            if remaining > 0:
                mins, secs = divmod(int(remaining), 60)
                hrs, mins = divmod(mins, 60)
                if hrs:
                    countdown = f"{hrs}h {mins:02d}m"
                else:
                    countdown = f"{mins:02d}m {secs:02d}s"
                status_text = (
                    f"[dim]Waiting — next cycle in [/dim][yellow]{countdown}[/yellow]"
                    f"[dim] ({self._next_cycle_at.strftime('%H:%M %Z')})[/dim]"
                )
            else:
                status_text = "[yellow]Starting next cycle…[/yellow]"
        else:
            status_text = f"[dim]{markup_escape(self._phase)}[/dim]"

        pos_label = (
            f"  [dim]|[/dim]  {n_long}L/[orange1]{n_short}S[/orange1]"
            if n_short > 0
            else f"  [dim]|[/dim]  {n_long} long"
        )
        self._layout["header"].update(
            Panel(
                f"[bold cyan]Hedge Fund Manager[/bold cyan]"
                f"  [dim]|[/dim]  [bold]{self._trade_date}[/bold]"
                f"  [dim]|[/dim]  [bold]${total:,.2f}[/bold] total"
                f"  [dim]|[/dim]  ${cash:,.2f} cash"
                + pos_label
                + f"  [dim]|[/dim]  [{pnl_color}]{realized:+,.2f} realized P&L[/{pnl_color}]"
                + f"  [dim]|[/dim]  {status_text}",
                border_style="cyan",
                padding=(0, 2),
            )
        )

    def _render_tickers(self) -> None:
        table = Table(
            show_header=True,
            header_style="bold magenta",
            box=box.SIMPLE_HEAD,
            expand=True,
            padding=(0, 2),
        )
        table.add_column("Ticker", style="cyan", justify="center", width=14)
        table.add_column("Signal", justify="center", width=18)

        for ticker in self._tickers:
            rating = self._ticker_status.get(ticker)
            if rating is None:
                if ticker in self._analysing or ticker == self._current_ticker:
                    status_cell: Any = Spinner(
                        "dots", text="[blue]analysing…[/blue]", style="bold cyan"
                    )
                else:
                    status_cell = "[dim]pending[/dim]"
            elif rating == "error":
                style, label = _RATING_STYLE["error"]
                status_cell = f"[{style}]{label}[/{style}]"
            elif rating in _RATING_STYLE:
                style, label = _RATING_STYLE[rating]
                status_cell = f"[{style}]{label}[/{style}]"
            else:
                status_cell = Text(str(rating), style="yellow", justify="center")

            table.add_row(ticker, status_cell)

        # Show open long positions below the ticker list
        positions = self._portfolio.get("positions", {})
        short_positions = self._portfolio.get("short_positions", {})
        if positions or short_positions:
            table.add_row("─" * 14, "─" * 18, style="dim")
        for t, pos in list(positions.items())[:8]:
            mv = pos.get("market_value")
            unr_pct = pos.get("unrealized_pct")
            pnl_col = _pnl_color(unr_pct)
            table.add_row(
                f"[dim]{t} ▲[/dim]",
                f"[dim]{_fmt_money(mv)}  [{pnl_col}]{_fmt_pct(unr_pct)}[/{pnl_col}][/dim]",
            )
        for t, pos in list(short_positions.items())[:8]:
            unr_pct = pos.get("unrealized_pct")
            pnl_col = _pnl_color(unr_pct)
            liability = pos.get("liability")
            table.add_row(
                f"[orange1]{t} ▼[/orange1]",
                f"[orange1]{_fmt_money(liability)}  [{pnl_col}]{_fmt_pct(unr_pct)}[/{pnl_col}][/orange1]",
            )

        self._layout["tickers"].update(
            Panel(
                table,
                title="Tickers & Positions",
                border_style="cyan",
                padding=(1, 1),
            )
        )

    def _render_messages(self) -> None:
        table = Table(
            show_header=True,
            header_style="bold magenta",
            box=box.MINIMAL,
            show_lines=True,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("Time", style="cyan", width=8, justify="center")
        table.add_column("Type", style="green", width=8, justify="center")
        table.add_column("Content", no_wrap=False, ratio=1)

        all_msgs: List[Tuple[str, str, str]] = []
        for ts, tool_name, args_str in self._tool_calls:
            all_msgs.append((ts, "Tool", f"{tool_name}: {args_str}"))
        for ts, mtype, content in self._messages:
            all_msgs.append((ts, mtype, content[:200]))

        all_msgs.sort(key=lambda x: x[0], reverse=True)
        for ts, mtype, content in all_msgs[:14]:
            table.add_row(ts, mtype, Text(content, overflow="fold"))

        self._layout["messages"].update(
            Panel(
                table,
                title="Messages & Tools",
                border_style="blue",
                padding=(1, 1),
            )
        )

    def _render_analysis(self) -> None:
        if self._current_section_content:
            title = _SECTION_TITLES.get(
                self._current_section or "", "Analysis"
            )
            if self._current_section in ("manager_decision", "orders", "complete"):
                title = {
                    "manager_decision": "Hedge Fund Manager Decision",
                    "orders": "Order Execution",
                    "complete": "Cycle Summary",
                }.get(self._current_section, "Analysis")
            content: Any = Markdown(self._current_section_content[:5000])
        else:
            title = "Waiting for analysis…"
            content = "[italic dim]Analysis will appear here as agents produce reports.[/italic dim]"

        self._layout["analysis"].update(
            Panel(content, title=title, border_style="green", padding=(1, 2))
        )

    def _render_footer(self) -> None:
        elapsed = time.monotonic() - self._start_time
        elapsed_str = f"⏱ {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"

        done = sum(1 for s in self._ticker_status.values() if s is not None)
        total = len(self._tickers)

        tokens_in = self._stats.get("tokens_in", 0)
        tokens_out = self._stats.get("tokens_out", 0)
        tokens_str = (
            f"Tokens: {_fmt_k(tokens_in)}↑ {_fmt_k(tokens_out)}↓"
            if tokens_in > 0 or tokens_out > 0
            else "Tokens: --"
        )

        parts = [
            f"Tickers: {done}/{total}",
            f"LLM: {self._stats.get('llm_calls', 0)}",
            f"Tools: {self._stats.get('tool_calls', 0)}",
            tokens_str,
            elapsed_str,
        ]

        t = Table(show_header=False, box=None, padding=(0, 2), expand=True)
        t.add_column("Stats", justify="center")
        t.add_row(" | ".join(parts))
        self._layout["footer"].update(Panel(t, border_style="grey50"))


# ------------------------------------------------------------------
# Post-cycle rich summary (printed after Live exits)
# ------------------------------------------------------------------


def print_cycle_summary(cycle_result: Any) -> None:
    """Print a rich summary after the Live context has exited."""
    from rich.rule import Rule

    console.print()
    console.print(Rule(f"Cycle Complete — {cycle_result.trade_date}", style="bold green"))
    console.print()

    # Signals table
    sig_table = Table(
        title="TradingAgents Signals",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    sig_table.add_column("Ticker", style="cyan", justify="center")
    sig_table.add_column("Rating", justify="center")
    sig_table.add_column("Asset", style="dim", justify="center")
    for s in cycle_result.signals:
        if s.rating in _RATING_STYLE:
            style, label = _RATING_STYLE[s.rating]
            rating_cell = f"[{style}]{label}[/{style}]"
        else:
            rating_cell = Text(str(s.rating), style="yellow", justify="center")
        sig_table.add_row(s.ticker, rating_cell, s.asset_type)
    console.print(sig_table)
    console.print()

    # Orders table
    orders = [o for o in cycle_result.orders if o.action != "hold"]
    if orders:
        ord_table = Table(
            title="Orders Executed",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
        )
        ord_table.add_column("Action", justify="center")
        ord_table.add_column("Ticker", style="cyan", justify="center")
        ord_table.add_column("Value", justify="right")
        ord_table.add_column("Price", justify="right")
        ord_table.add_column("Executed", justify="center")
        ord_table.add_column("Reasoning")
        for o in orders:
            action_style = "green" if o.action == "buy" else "red"
            val = f"${o.value:,.2f}" if o.value else "n/a"
            price = f"${o.price:,.4f}" if o.price else "n/a"
            ok = "[green]✓[/green]" if o.executed else "[red]✗[/red]"
            ord_table.add_row(
                f"[{action_style}]{o.action.upper()}[/{action_style}]",
                o.ticker, val, price, ok, o.reasoning,
            )
        console.print(ord_table)
        console.print()

    # Portfolio summary
    after = cycle_result.portfolio_after
    pnl_color = "green" if cycle_result.cycle_pnl >= 0 else "red"
    console.print(
        Panel(
            f"[bold]Total Value:[/bold]  ${after['total_value']:,.2f}\n"
            f"[bold]Cash:[/bold]         ${after['cash']:,.2f}\n"
            f"[bold]Cycle P&L:[/bold]    "
            f"[{pnl_color}]{cycle_result.cycle_pnl:+,.2f}[/{pnl_color}]\n"
            f"[bold]Realized P&L:[/bold] ${after['realized_pnl']:+,.2f}  (all-time)",
            title="Post-Trade Portfolio",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()


def _fmt_k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _fmt_pct(pct: Optional[float]) -> str:
    if pct is not None and math.isfinite(pct):
        return f"{pct:+.1f}%"
    return "n/a"


def _fmt_money(value: Optional[float]) -> str:
    if value is not None and math.isfinite(value):
        return f"${value:,.0f}"
    return "n/a"


def _pnl_color(pct: Optional[float]) -> str:
    if pct is None or not math.isfinite(pct):
        return "dim"
    return "green" if pct >= 0 else "red"
