"""Walk-forward backtest runner."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from backtest.config import BacktestConfig
from backtest.day_log import write_day_log
from backtest.portfolio import LeveragedPortfolio
from backtest.scoring import (
    exit_trading_day,
    fetch_close_price,
    fetch_holding_bars,
    HOLD_RATINGS,
    holding_window_dates,
    last_n_trading_days,
    parse_price_target,
    parse_stop_loss,
    price_change_pct,
    rating_to_side,
    score_signal_path,
    trading_days_range,
)
from tradingagents.agents.utils.rating import parse_rating
from tradingagents.dataflows.returns import fetch_forward_return
from tradingagents.graph.trading_graph import TradingAgentsGraph

logger = logging.getLogger(__name__)


@dataclass
class BacktestDayResult:
    trade_date: str
    rating: str
    entry_price: Optional[float]
    signal_exit_date: Optional[str]
    exit_price: Optional[float]
    price_change_pct: Optional[float]
    price_target: Optional[float]
    stop_loss: Optional[float]
    score_method: Optional[str]
    score_detail: Optional[str]
    raw_return: Optional[float]
    alpha_return: Optional[float]
    holding_days_actual: Optional[int]
    correct: Optional[bool]
    traded: bool
    trade_side: Optional[str]
    trade_entry_date: Optional[str]
    trade_exit_date: Optional[str]
    trade_pnl: Optional[float]
    final_trade_decision_excerpt: str
    dry_run: bool
    skipped_entry: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BacktestDayResult":
        fields = cls.__dataclass_fields__
        return cls(**{k: data.get(k) for k in fields})


@dataclass
class BacktestRunResult:
    config: BacktestConfig
    trading_days: List[str]
    day_results: List[BacktestDayResult]
    starting_equity: float
    ending_equity: float
    total_return_pct: float
    closed_trades: list
    equity_curve: list


class BacktestRunner:
    """Execute a walk-forward backtest over historical trading days."""

    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.cache_dir = config.cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        safe = config.ticker.replace("/", "_")
        self.day_log_dir = config.results_dir / safe / "day_logs"
        self.day_log_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, trade_date: str) -> Path:
        return self.cache_dir / f"{trade_date}.json"

    def _load_cached(self, trade_date: str) -> Optional[BacktestDayResult]:
        path = self._cache_path(trade_date)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return BacktestDayResult.from_dict(data)
        except Exception as exc:
            logger.warning("Failed to load cache for %s: %s", trade_date, exc)
            return None

    def _save_cached(self, result: BacktestDayResult) -> None:
        path = self._cache_path(result.trade_date)
        path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        write_day_log(result, self.config.ticker, self.day_log_dir)

    def _fill_price_fields(
        self,
        result: BacktestDayResult,
        trading_days: List[str],
    ) -> BacktestDayResult:
        """Backfill exit price fields for older cache entries missing them."""
        updates = result.to_dict()
        if not updates.get("signal_exit_date"):
            updates["signal_exit_date"] = exit_trading_day(
                trading_days,
                result.trade_date,
                self.config.holding_days,
            )
        if updates.get("signal_exit_date"):
            updates["exit_price"] = fetch_close_price(
                self.config.ticker,
                updates["signal_exit_date"],
            )
            updates["price_change_pct"] = price_change_pct(
                updates.get("entry_price"),
                updates.get("exit_price"),
            )
        if updates.get("rating") in HOLD_RATINGS:
            updates["correct"] = None
            updates["score_method"] = "none"
        else:
            window = holding_window_dates(
                trading_days,
                result.trade_date,
                self.config.holding_days,
            )
            bars = fetch_holding_bars(self.config.ticker, window)
            correct, method, detail = score_signal_path(
                rating=updates["rating"],
                bars=bars,
                take_profit=updates.get("price_target"),
                stop_loss=updates.get("stop_loss"),
                raw_return=updates.get("raw_return"),
                entry_price=updates.get("entry_price"),
            )
            updates["correct"] = correct
            updates["score_method"] = method
            updates["score_detail"] = detail
        return BacktestDayResult.from_dict(updates)

    def _run_agents(
        self, trade_date: str,
    ) -> tuple[str, str, Optional[float], Optional[float]]:
        ta = TradingAgentsGraph(
            selected_analysts=self.config.analysts,
            config=self.config.tradingagents_config(),
            backtest_mode=True,
        )
        asset_type = self.config.asset_type()
        final_state, _decision = ta.propagate(
            self.config.ticker,
            trade_date,
            asset_type=asset_type,
        )
        decision_text = final_state.get("final_trade_decision") or ""
        trader_text = final_state.get("trader_investment_plan") or ""
        rating = parse_rating(decision_text)
        price_target = parse_price_target(decision_text)
        stop_loss = parse_stop_loss(trader_text)
        excerpt = decision_text[:500]
        return rating, excerpt, price_target, stop_loss

    def _score_day(
        self,
        rating: str,
        trade_date: str,
        trading_days: List[str],
        entry_price: Optional[float],
        price_target: Optional[float],
        stop_loss: Optional[float],
        raw_return: Optional[float],
    ) -> tuple[Optional[bool], Optional[str], Optional[str]]:
        window = holding_window_dates(
            trading_days, trade_date, self.config.holding_days,
        )
        bars = fetch_holding_bars(self.config.ticker, window)
        correct, method, detail = score_signal_path(
            rating=rating,
            bars=bars,
            take_profit=price_target,
            stop_loss=stop_loss,
            raw_return=raw_return,
            entry_price=entry_price,
        )
        return correct, method, detail

    def _process_day(
        self,
        trade_date: str,
        trading_days: List[str],
        portfolio: LeveragedPortfolio,
    ) -> BacktestDayResult:
        if self.config.resume:
            cached = self._load_cached(trade_date)
            if cached is not None:
                stale_dry_run = cached.dry_run and not self.config.dry_run
                if not stale_dry_run:
                    cached = self._fill_price_fields(cached, trading_days)
                    self._save_cached(cached)
                    self._apply_cached_trade(cached, trade_date, portfolio)
                    return cached
                logger.info(
                    "Re-running %s for %s (cached entry was dry-run)",
                    trade_date,
                    self.config.ticker,
                )

        entry_price = fetch_close_price(self.config.ticker, trade_date)
        signal_exit_date = exit_trading_day(
            trading_days, trade_date, self.config.holding_days
        )
        exit_price = (
            fetch_close_price(self.config.ticker, signal_exit_date)
            if signal_exit_date
            else None
        )
        pct_change = price_change_pct(entry_price, exit_price)
        trade_pnl: Optional[float] = self._close_due_trades(trade_date, portfolio)
        skipped_entry = False
        price_target: Optional[float] = None
        stop_loss: Optional[float] = None
        score_method: Optional[str] = None
        score_detail: Optional[str] = None

        if self.config.dry_run:
            rating = "Hold"
            excerpt = "(dry-run — no LLM call)"
        else:
            rating, excerpt, price_target, stop_loss = self._run_agents(trade_date)

        benchmark = self.config.benchmark_ticker()
        raw, alpha, actual_days = fetch_forward_return(
            self.config.ticker,
            trade_date,
            holding_days=self.config.holding_days,
            benchmark=benchmark,
        )
        correct, score_method, score_detail = self._score_day(
            rating, trade_date, trading_days, entry_price,
            price_target, stop_loss, raw,
        )

        traded = False
        trade_side: Optional[str] = None
        trade_entry_date: Optional[str] = None
        trade_exit_date: Optional[str] = None

        side = rating_to_side(rating)
        if side and portfolio.is_flat and entry_price is not None:
            exit_date = exit_trading_day(
                trading_days, trade_date, self.config.holding_days
            )
            if exit_date:
                traded = portfolio.open_position(
                    ticker=self.config.ticker,
                    side=side,
                    price=entry_price,
                    entry_date=trade_date,
                    exit_date=exit_date,
                )
                if traded:
                    trade_side = side
                    trade_entry_date = trade_date
                    trade_exit_date = exit_date
            else:
                skipped_entry = True
        elif side and not portfolio.is_flat:
            skipped_entry = True

        portfolio.mark_equity(trade_date)

        result = BacktestDayResult(
            trade_date=trade_date,
            rating=rating,
            entry_price=entry_price,
            signal_exit_date=signal_exit_date,
            exit_price=exit_price,
            price_change_pct=pct_change,
            price_target=price_target,
            stop_loss=stop_loss,
            score_method=score_method,
            score_detail=score_detail,
            raw_return=raw,
            alpha_return=alpha,
            holding_days_actual=actual_days,
            correct=correct,
            traded=traded,
            trade_side=trade_side,
            trade_entry_date=trade_entry_date,
            trade_exit_date=trade_exit_date,
            trade_pnl=trade_pnl,
            final_trade_decision_excerpt=excerpt,
            dry_run=self.config.dry_run,
            skipped_entry=skipped_entry,
        )
        self._save_cached(result)
        return result

    def _close_due_trades(
        self,
        trade_date: str,
        portfolio: LeveragedPortfolio,
    ) -> Optional[float]:
        """Close any open trade whose exit date has arrived. Returns P&L if closed."""
        if (
            portfolio.open_trade is None
            or portfolio.open_trade.exit_date > trade_date
        ):
            return None
        exit_price = fetch_close_price(
            self.config.ticker,
            portfolio.open_trade.exit_date,
        )
        if exit_price is None:
            return None
        closed = portfolio.close_position(exit_price, portfolio.open_trade.exit_date)
        return closed.pnl if closed else None

    def _apply_cached_trade(
        self,
        cached: BacktestDayResult,
        trade_date: str,
        portfolio: LeveragedPortfolio,
    ) -> None:
        """Replay portfolio effects from a cached day result."""
        self._close_due_trades(trade_date, portfolio)

        if cached.traded and portfolio.is_flat and cached.entry_price:
            side = cached.trade_side or rating_to_side(cached.rating)
            if side and cached.trade_exit_date:
                portfolio.open_position(
                    ticker=self.config.ticker,
                    side=side,
                    price=cached.entry_price,
                    entry_date=cached.trade_entry_date or trade_date,
                    exit_date=cached.trade_exit_date,
                )
        portfolio.mark_equity(trade_date)

    def run(self) -> BacktestRunResult:
        end = date.today() - timedelta(days=self.config.end_buffer_days)
        if self.config.run_days is not None:
            run_days = sorted(self.config.run_days)
        else:
            run_days = last_n_trading_days(
                self.config.ticker,
                n=self.config.n_days,
                end=end,
            )
        if not run_days:
            raise ValueError(f"No trading days to run for {self.config.ticker}")

        last_run = run_days[-1]
        exit_calendar_end = (
            date.fromisoformat(last_run) + timedelta(days=self.config.holding_days * 3)
        ).strftime("%Y-%m-%d")
        trading_days = trading_days_range(
            self.config.ticker,
            start_date=run_days[0],
            end_date=exit_calendar_end,
        )

        portfolio = LeveragedPortfolio(
            starting_capital=self.config.starting_capital,
            leverage=self.config.leverage,
            position_pct=self.config.position_pct,
        )

        day_results: List[BacktestDayResult] = []
        for trade_date in run_days:
            if self.config.report_only:
                cached = self._load_cached(trade_date)
                if cached is None:
                    logger.warning("No cached result for %s — skipping", trade_date)
                    continue
                cached = self._fill_price_fields(cached, trading_days)
                self._save_cached(cached)
                self._apply_cached_trade(cached, trade_date, portfolio)
                day_results.append(cached)
                continue

            logger.info("Backtest day %s for %s", trade_date, self.config.ticker)
            result = self._process_day(trade_date, trading_days, portfolio)
            day_results.append(result)

        if portfolio.open_trade is not None:
            exit_date = portfolio.open_trade.exit_date
            exit_price = fetch_close_price(self.config.ticker, exit_date)
            if exit_price is not None:
                closed = portfolio.close_position(exit_price, exit_date)
                if closed and day_results:
                    last = day_results[-1]
                    day_results[-1] = BacktestDayResult(
                        **{
                            **last.to_dict(),
                            "trade_pnl": closed.pnl,
                        }
                    )
                    self._save_cached(day_results[-1])

        return BacktestRunResult(
            config=self.config,
            trading_days=run_days,
            day_results=day_results,
            starting_equity=portfolio.starting_capital,
            ending_equity=portfolio.equity,
            total_return_pct=portfolio.total_return_pct(),
            closed_trades=[asdict(t) for t in portfolio.closed_trades],
            equity_curve=portfolio.equity_curve,
        )
