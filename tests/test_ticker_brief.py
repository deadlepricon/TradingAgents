"""Tests for the shared desk-context contract handed to every agent.

Covers the three things that previously never reached the graph — what the
fund holds, why the cycle fired, and that a stop just tripped — plus the
deterministic price structure that replaces LLM-quoted levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from tradingagents.agents.utils.context import (
    FundPolicy,
    MarketSnapshot,
    PositionState,
    TickerBrief,
)


def _ohlcv(closes, start="2026-05-01"):
    """Synthetic daily bars with a plausible intrabar range."""
    dates = pd.date_range(start=start, periods=len(closes), freq="D")
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "Date": dates,
        "Open": closes * 0.995,
        "High": closes * 1.01,
        "Low": closes * 0.99,
        "Close": closes,
        "Volume": np.full(len(closes), 1_000_000.0),
    })


@pytest.mark.unit
class TestMarketSnapshotComputation:
    def _compute(self, closes, **kwargs):
        from tradingagents.dataflows import market_data_validator as mdv

        with patch.object(mdv, "load_ohlcv", return_value=_ohlcv(closes)):
            return mdv.compute_market_snapshot("TEST", "2026-08-14", **kwargs)

    def test_uptrend_is_classified_as_trending_up(self):
        snap = self._compute(list(np.linspace(100, 160, 60)))
        assert snap["regime"] == "trending_up"
        assert snap["last_close"] == pytest.approx(160.0)

    def test_downtrend_is_classified_as_trending_down(self):
        snap = self._compute(list(np.linspace(160, 100, 60)))
        assert snap["regime"] == "trending_down"

    def test_choppy_series_is_not_forced_into_a_trend(self):
        closes = [100 + (3 if i % 2 else -3) for i in range(60)]
        snap = self._compute(closes)
        assert snap["regime"] in {"range", "unclear"}

    def test_stop_distance_scales_with_the_atr_multiple(self):
        closes = list(np.linspace(100, 160, 60))
        two_x = self._compute(closes, stop_atr_multiple=2.0)
        three_x = self._compute(closes, stop_atr_multiple=3.0)
        assert two_x["atr_14"] is not None
        assert three_x["suggested_stop_distance"] == pytest.approx(
            two_x["suggested_stop_distance"] * 1.5
        )

    def test_support_and_resistance_come_from_the_lookback_window(self):
        closes = list(np.linspace(100, 160, 60))
        snap = self._compute(closes, look_back_days=10)
        assert snap["lookback_days"] == 10
        # Only the final 10 bars are in scope, so support sits near the end.
        assert snap["support"] > 140
        assert snap["resistance"] == pytest.approx(160 * 1.01)

    def test_missing_data_raises_for_the_caller_to_fail_open(self):
        from tradingagents.dataflows import market_data_validator as mdv

        with patch.object(mdv, "load_ohlcv", return_value=pd.DataFrame()):
            with pytest.raises(ValueError):
                mdv.compute_market_snapshot("TEST", "2026-08-14")


@pytest.mark.unit
class TestMarketSnapshotRendering:
    def test_renders_atr_and_a_noise_aware_stop_warning(self):
        text = MarketSnapshot(
            last_close=150.0, atr_14=4.5, atr_pct=3.0, adx=30.0,
            sma_20=145.0, sma_50=140.0, regime="trending_up",
            support=132.0, resistance=158.0, suggested_stop_distance=9.0,
            lookback_days=30, as_of="2026-08-14",
        ).render()
        assert "ATR(14): $4.50" in text
        assert "trending_up" in text
        assert "one ATR" in text
        assert "source of truth" in text

    def test_renders_nothing_without_a_price(self):
        assert MarketSnapshot().render() == ""

    def test_from_dict_ignores_unknown_keys(self):
        snap = MarketSnapshot.from_dict({"last_close": 10.0, "not_a_field": 1})
        assert snap.last_close == 10.0


@pytest.mark.unit
class TestTickerBriefRendering:
    def test_empty_brief_renders_nothing(self):
        assert TickerBrief(ticker="NVDA", trade_date="2026-08-14").render() == ""

    def test_open_position_frames_the_task_as_management(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            position=PositionState(
                side="long", shares=10.0, entry_price=150.0,
                current_price=160.0, unrealized_pct=6.67,
                pct_of_portfolio=12.0, stop_loss=141.0, take_profit=172.0,
                days_held=4, rating_at_entry="Buy",
                entry_reason="Breakout above the 50 SMA.",
            ),
        ).render()
        assert "LONG" in text
        assert "Unrealized +6.67%" in text
        assert "12.0% of portfolio" in text
        assert "stop $141.00" in text
        assert "Held for 4 day(s)" in text
        assert "not opening a fresh one" in text

    def test_flat_is_stated_explicitly_when_policy_is_known(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            policy=FundPolicy(holding_horizon="3-10 trading days (swing)"),
        ).render()
        assert "Flat." in text

    def test_cycle_reason_reaches_the_prompt(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            cycle_reason="volume spike 3.2x trailing average",
        ).render()
        assert "why this instrument is being analysed now" in text.lower()
        assert "volume spike 3.2x" in text

    def test_recent_exit_warns_against_reflexive_reentry(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            recent_exits=["SELL at $141.0000 — stop loss"],
        ).render()
        assert "stop loss" in text
        assert "needs a specific reason" in text

    def test_policy_states_the_holding_horizon(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            policy=FundPolicy(
                holding_horizon="3-10 trading days (swing)",
                max_position_pct=25.0, cash_pct=40.0,
                gross_exposure_pct=60.0, open_position_count=3,
            ),
        ).render()
        assert "3-10 trading days (swing)" in text
        assert "not to an intraday" in text
        assert "Maximum single position: 25%" in text

    def test_past_context_is_framed_as_the_agent_s_own_track_record(self):
        text = TickerBrief(
            ticker="NVDA", trade_date="2026-08-14",
            past_context="[2026-08-01 | NVDA | Buy | +3.2% | +1.1% | 5d]",
        ).render()
        assert "your own past calls" in text
        assert "do not\nrepeat it" in text or "do not repeat it" in text


@pytest.mark.unit
class TestBriefReachesAgents:
    def test_state_helper_is_empty_when_no_brief_was_built(self):
        from tradingagents.agents.utils.agent_utils import get_ticker_brief_from_state

        assert get_ticker_brief_from_state({}) == ""
        assert get_ticker_brief_from_state({"ticker_brief": "   "}) == ""

    def test_market_analyst_prompt_carries_the_brief(self):
        from tests.test_agent_prompt_hygiene import _RecordingLLM, _analyst_state
        from tradingagents.agents.analysts.market_analyst import create_market_analyst

        llm = _RecordingLLM()
        create_market_analyst(llm)(
            _analyst_state(ticker_brief="## Desk context\n\nvolume spike 3.2x")
        )
        assert "volume spike 3.2x" in llm.system_text

    def test_debate_agent_prompt_carries_the_brief(self):
        from tests.test_agent_prompt_hygiene import _RecordingLLM, _debate_state
        from tradingagents.agents.researchers.bull_researcher import (
            create_bull_researcher,
        )

        llm = _RecordingLLM()
        create_bull_researcher(llm)(
            _debate_state(ticker_brief="## Desk context\n\nLONG 10 units")
        )
        assert "LONG 10 units" in llm.system_text

    def test_trader_prompt_carries_the_brief(self):
        """The trader sets stops, so the computed ATR must reach it."""
        from tests.test_structured_agents import (
            _make_trader_state,
            _structured_trader_llm,
        )
        from tradingagents.agents.trader.trader import create_trader

        captured = {}
        llm = _structured_trader_llm(captured)
        create_trader(llm)(
            _make_trader_state(ticker_brief="## Desk context\n\nATR(14): $4.50")
        )
        user_content = "\n".join(
            m["content"] for m in captured["prompt"] if m["role"] == "user"
        )
        assert "ATR(14): $4.50" in user_content


@pytest.mark.unit
class TestSessionPositionState:
    def _session(self):
        from hedge_fund.session import HedgeFundSession

        return HedgeFundSession.__new__(HedgeFundSession)

    def test_long_position_is_described(self):
        snapshot = {
            "total_value": 100_000.0,
            "positions": {
                "NVDA": {
                    "shares": 50.0, "avg_cost": 150.0, "current_price": 160.0,
                    "market_value": 8000.0, "unrealized_pct": 6.67,
                    "entry_date": "2026-08-10T00:00:00+00:00",
                    "plan": {"stop_loss": 141.0, "take_profit": 172.0,
                             "rating_at_entry": "Buy", "entry_reason": "Breakout."},
                }
            },
            "short_positions": {},
        }
        state = self._session()._position_state("NVDA", snapshot, {})
        assert state.side == "long"
        assert state.entry_price == 150.0
        assert state.stop_loss == 141.0
        assert state.pct_of_portfolio == pytest.approx(8.0)

    def test_short_position_is_described(self):
        snapshot = {
            "total_value": 100_000.0,
            "positions": {},
            "short_positions": {
                "TSLA": {
                    "shares": 20.0, "entry_price": 300.0, "current_price": 280.0,
                    "liability": 5600.0, "unrealized_pct": 7.14,
                    "entry_date": "2026-08-12T00:00:00+00:00",
                    "plan": {"stop_loss": 315.0, "take_profit": 255.0,
                             "rating_at_entry": "Sell", "entry_reason": "Breakdown."},
                }
            },
        }
        state = self._session()._position_state("TSLA", snapshot, {})
        assert state.side == "short"
        assert state.entry_price == 300.0
        assert state.stop_loss == 315.0

    def test_flat_ticker_has_no_position_state(self):
        snapshot = {"total_value": 100_000.0, "positions": {}, "short_positions": {}}
        assert self._session()._position_state("NVDA", snapshot, {}) is None
