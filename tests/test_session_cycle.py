"""Tests for HedgeFundSession.run_cycle ticker-subset and trigger-context handling."""

from unittest.mock import MagicMock, patch

import pytest

from hedge_fund.manager import ManagerDecision


def _snapshot() -> dict:
    return {
        "cash": 100_000.0,
        "total_value": 100_000.0,
        "total_long_value": 0.0,
        "total_short_liability": 0.0,
        "realized_pnl": 0.0,
        "positions": {},
        "short_positions": {},
    }


def make_session(tickers):
    from hedge_fund.session import HedgeFundSession

    with patch("hedge_fund.session.Portfolio") as portfolio_cls, \
         patch("hedge_fund.session.Watchlist") as watchlist_cls, \
         patch("hedge_fund.session.HedgeFundManager") as manager_cls:
        portfolio = portfolio_cls.return_value
        portfolio.positions = {}
        portfolio.short_positions = {}
        portfolio.get_prices.return_value = {t: 100.0 for t in tickers}
        portfolio.snapshot.return_value = _snapshot()
        portfolio.enforce_exits.return_value = []

        watchlist_cls.return_value.list.return_value = list(tickers)

        manager = manager_cls.return_value
        manager.decide.return_value = ManagerDecision(
            orders=[],
            overall_thesis="hold everything",
            market_outlook="calm",
        )

        session = HedgeFundSession(tickers=list(tickers))

    # Avoid touching real cycle logs and graphs
    session._load_last_cycle = lambda: None
    session._persist_cycle = lambda result: None
    session._get_graph = lambda: (MagicMock(), MagicMock())
    return session


@pytest.mark.unit
class TestRunCycleSubset:
    def test_subset_cycle_analyses_only_triggered_tickers(self):
        session = make_session(["NVDA", "AAPL", "BTC-USD"])

        analysed = []

        def fake_gather(ta, tickers, trade_date, stats_handler=None, display=None):
            from hedge_fund.session import SignalResult

            analysed.extend(tickers)
            return [
                SignalResult(
                    ticker=t, rating="Hold", thesis="n/a", asset_type="stock"
                )
                for t in tickers
            ]

        session._gather_signals = fake_gather

        result = session.run_cycle(
            trade_date="2026-06-11",
            show_ui=False,
            tickers=["NVDA"],
            trigger_context={"NVDA": "price moved +2.1%"},
        )

        assert analysed == ["NVDA"]
        assert [s.ticker for s in result.signals] == ["NVDA"]
        assert result.trigger_reasons == {"NVDA": "price moved +2.1%"}

    def test_full_cycle_uses_whole_watchlist_by_default(self):
        session = make_session(["NVDA", "AAPL"])

        analysed = []

        def fake_gather(ta, tickers, trade_date, stats_handler=None, display=None):
            from hedge_fund.session import SignalResult

            analysed.extend(tickers)
            return [
                SignalResult(
                    ticker=t, rating="Hold", thesis="n/a", asset_type="stock"
                )
                for t in tickers
            ]

        session._gather_signals = fake_gather

        result = session.run_cycle(trade_date="2026-06-11", show_ui=False)

        assert analysed == ["NVDA", "AAPL"]
        assert result.trigger_reasons == {}

    def test_cycle_records_monitor_baseline(self):
        session = make_session(["NVDA"])

        def fake_gather(ta, tickers, trade_date, stats_handler=None, display=None):
            from hedge_fund.session import SignalResult

            return [
                SignalResult(
                    ticker=t, rating="Hold", thesis="n/a", asset_type="stock"
                )
                for t in tickers
            ]

        session._gather_signals = fake_gather
        session.run_cycle(trade_date="2026-06-11", show_ui=False)

        # The analysed ticker enters cooldown and has a fresh price baseline
        assert session.monitor.in_cooldown("NVDA")
        assert session.monitor._baseline_prices["NVDA"] == 100.0


@pytest.mark.unit
class TestForcedExitCycleAccounting:
    def test_cycle_pnl_includes_forced_exit(self, tmp_path):
        from hedge_fund.portfolio import Portfolio
        from hedge_fund.session import HedgeFundSession
        from hedge_fund.trade_rules import PositionPlan
        from hedge_fund.manager import ManagerDecision

        port = Portfolio(
            path=tmp_path / "portfolio.json",
            trades_path=tmp_path / "trades.jsonl",
        )
        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=57_000.0,
            take_profit=70_000.0,
            rating_at_entry="Buy",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="long",
        )
        port.buy("BTC-USD", 0.1, 60_000.0, plan=plan)
        realized_before = port.realized_pnl
        value_before_exit = port.total_value(prices={"BTC-USD": 56_000.0})

        with patch("hedge_fund.session.Watchlist") as watchlist_cls, \
             patch("hedge_fund.session.HedgeFundManager") as manager_cls:
            watchlist_cls.return_value.list.return_value = ["BTC-USD"]
            manager_cls.return_value.decide.return_value = ManagerDecision(
                orders=[],
                overall_thesis="flat",
                market_outlook="calm",
            )
            session = HedgeFundSession(tickers=["BTC-USD"])

        session.portfolio = port
        session._load_last_cycle = lambda: None
        session._persist_cycle = lambda result: None
        session._get_graph = lambda: (MagicMock(), MagicMock())

        def fake_gather(ta, tickers, trade_date, stats_handler=None, display=None):
            from hedge_fund.session import SignalResult

            return [
                SignalResult(
                    ticker=t, rating="Hold", thesis="n/a", asset_type="crypto"
                )
                for t in tickers
            ]

        session._gather_signals = fake_gather
        session.portfolio.get_prices = lambda tickers: {"BTC-USD": 56_000.0}

        result = session.run_cycle(trade_date="2026-06-11", show_ui=False)

        assert len(result.forced_exits) == 1
        assert result.forced_exits[0].reason == "stop_loss"
        # Pre-exit snapshot keeps the open position in "before"; MTM total_value
        # is flat across the exit, but realized P&L absorbs the stop loss.
        assert result.portfolio_before["total_value"] == pytest.approx(value_before_exit)
        assert "BTC-USD" in result.portfolio_before["positions"]
        assert "BTC-USD" not in result.portfolio_after["positions"]
        assert result.portfolio_after["realized_pnl"] < realized_before
        assert "BTC-USD" not in session.portfolio.positions

    def test_reentry_blocked_same_cycle_after_forced_exit(self, tmp_path):
        from hedge_fund.portfolio import Portfolio
        from hedge_fund.session import HedgeFundSession
        from hedge_fund.trade_rules import PositionPlan
        from hedge_fund.manager import ManagerDecision, Order

        port = Portfolio(
            path=tmp_path / "portfolio.json",
            trades_path=tmp_path / "trades.jsonl",
        )
        plan = PositionPlan(
            entry_reason="test",
            rules="",
            stop_loss=57_000.0,
            take_profit=70_000.0,
            rating_at_entry="Buy",
            opened_at="2026-06-05",
            entry_price=60_000.0,
            side="long",
        )
        port.buy("BTC-USD", 0.1, 60_000.0, plan=plan)

        with patch("hedge_fund.session.Watchlist") as watchlist_cls, \
             patch("hedge_fund.session.HedgeFundManager") as manager_cls:
            watchlist_cls.return_value.list.return_value = ["BTC-USD"]
            manager_cls.return_value.decide.return_value = ManagerDecision(
                orders=[
                    Order(
                        ticker="BTC-USD",
                        action="buy",
                        pct_of_portfolio=10.0,
                        reasoning="Buy the dip",
                    )
                ],
                overall_thesis="re-enter",
                market_outlook="calm",
            )
            session = HedgeFundSession(tickers=["BTC-USD"])

        session.portfolio = port
        session._load_last_cycle = lambda: None
        session._persist_cycle = lambda result: None
        session._get_graph = lambda: (MagicMock(), MagicMock())

        def fake_gather(ta, tickers, trade_date, stats_handler=None, display=None):
            from hedge_fund.session import SignalResult

            return [
                SignalResult(
                    ticker=t, rating="Buy", thesis="dip", asset_type="crypto"
                )
                for t in tickers
            ]

        session._gather_signals = fake_gather
        session.portfolio.get_prices = lambda tickers: {"BTC-USD": 56_000.0}

        result = session.run_cycle(trade_date="2026-06-11", show_ui=False)

        buy_orders = [o for o in result.orders if o.action == "buy"]
        assert buy_orders
        assert buy_orders[0].executed is False
        assert "Re-entry blocked" in (buy_orders[0].error or "")
        assert "BTC-USD" not in session.portfolio.positions
