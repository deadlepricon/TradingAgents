from .utils.agent_utils import create_msg_delete
from .utils.agent_states import AgentState, InvestDebateState, RiskDebateState

from .analysts.catalyst_analyst import create_catalyst_analyst
from .analysts.market_analyst import create_market_analyst
from .analysts.sentiment_analyst import (
    create_sentiment_analyst,
    create_social_media_analyst,  # deprecated alias kept for back-compat
)

from .managers.instrument_pm import create_instrument_pm
from .risk_mgmt.red_team import create_red_team

# ---------------------------------------------------------------------------
# Superseded agents.
#
# The Bull/Bear debate, the Research Manager, the Trader, and the three risk
# debaters were merged into the Instrument PM and the Red Team; the News and
# Fundamentals analysts were merged into the Catalyst Analyst. They are still
# importable so existing scripts, saved configs, and backtests keep running,
# but the default graph no longer wires them.
# ---------------------------------------------------------------------------
from .analysts.fundamentals_analyst import create_fundamentals_analyst
from .analysts.news_analyst import create_news_analyst
from .researchers.bear_researcher import create_bear_researcher
from .researchers.bull_researcher import create_bull_researcher
from .risk_mgmt.aggressive_debator import create_aggressive_debator
from .risk_mgmt.conservative_debator import create_conservative_debator
from .risk_mgmt.neutral_debator import create_neutral_debator
from .managers.research_manager import create_research_manager
from .managers.portfolio_manager import create_portfolio_manager
from .trader.trader import create_trader

__all__ = [
    "AgentState",
    "create_msg_delete",
    "InvestDebateState",
    "RiskDebateState",
    # Current roster
    "create_market_analyst",
    "create_sentiment_analyst",
    "create_catalyst_analyst",
    "create_instrument_pm",
    "create_red_team",
    # Superseded, retained for back-compat
    "create_bear_researcher",
    "create_bull_researcher",
    "create_research_manager",
    "create_fundamentals_analyst",
    "create_neutral_debator",
    "create_news_analyst",
    "create_aggressive_debator",
    "create_portfolio_manager",
    "create_conservative_debator",
    "create_social_media_analyst",  # deprecated; will be removed in a future version
    "create_trader",
]
