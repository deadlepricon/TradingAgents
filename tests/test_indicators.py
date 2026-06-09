"""Tests for supported technical indicator catalog."""

import pytest

from tradingagents.dataflows.symbol_utils import NoMarketDataError
from tradingagents.dataflows import y_finance
from tradingagents.dataflows.y_finance import get_stock_stats_indicators_window


@pytest.mark.unit
class TestSupportedIndicators:
    def test_day_trading_indicators_listed_in_catalog(self):
        try:
            get_stock_stats_indicators_window(
                "AAPL", "not_a_real_indicator_xyz", "2026-06-09", 5
            )
        except ValueError as exc:
            msg = str(exc)
        else:
            pytest.fail("expected ValueError for unknown indicator")

        for required in ("mfi", "adx", "cci", "close_20_sma"):
            assert required in msg

    def test_new_indicators_pass_catalog_check(self, monkeypatch):
        """Supported names pass validation (data fetch may still fail)."""

        def _raise_no_data(*args, **kwargs):
            raise NoMarketDataError("TEST", "TEST")

        monkeypatch.setattr(y_finance, "_get_stock_stats_bulk", _raise_no_data)

        for indicator in ("mfi", "adx", "cci", "close_20_sma"):
            with pytest.raises(NoMarketDataError):
                get_stock_stats_indicators_window("AAPL", indicator, "2026-06-09", 5)
