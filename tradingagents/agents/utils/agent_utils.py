import functools
import logging
from typing import Any, Mapping, Optional

import yfinance as yf
from langchain_core.messages import HumanMessage, RemoveMessage

# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_transactions,
    get_global_news
)
from tradingagents.agents.utils.market_data_validation_tools import (
    get_verified_market_snapshot
)

logger = logging.getLogger(__name__)


def get_language_instruction() -> str:
    """Return a prompt instruction for the configured output language.

    Returns empty string when English (default), so no extra tokens are used.
    Applied to every agent whose output reaches the saved report —
    analysts, researchers, debaters, research manager, trader, and
    portfolio manager — so a non-English run produces a fully localized
    report rather than a mix of languages.
    """
    from tradingagents.dataflows.config import get_config
    lang = get_config().get("output_language", "English")
    if lang.strip().lower() == "english":
        return ""
    return f" Write your entire response in {lang}."


def _concise_settings() -> tuple[bool, int]:
    from tradingagents.dataflows.config import get_config

    cfg = get_config()
    return bool(cfg.get("concise_outputs")), int(cfg.get("output_max_paragraphs", 2))


def get_brevity_instruction() -> str:
    """Prompt suffix capping prose length when ``concise_outputs`` is enabled."""
    concise, max_paragraphs = _concise_settings()
    if not concise:
        return ""
    return (
        f" Limit your written response to at most {max_paragraphs} short paragraphs."
        " Be direct and evidence-dense; omit repetition, filler, and section headers."
    )


def get_report_style_instruction(*, include_table: bool = True) -> str:
    """Closing instruction for analyst reports — verbose or concise per config."""
    concise, max_paragraphs = _concise_settings()
    lang = get_language_instruction()
    table = (
        " Append one compact markdown summary table at the end."
        if include_table
        else ""
    )
    if concise:
        return (
            f" Write at most {max_paragraphs} short paragraphs: lead with the"
            " directional view, cite only the strongest evidence, and skip"
            " narrative filler."
            + table
            + lang
        )
    return (
        " Write a very detailed and nuanced report with specific, actionable"
        " insights and supporting evidence to help traders make informed decisions."
        + table
        + lang
    )


def get_analyst_scope_adjective() -> str:
    """``concise`` or ``comprehensive`` for analyst task descriptions."""
    concise, _ = _concise_settings()
    return "concise" if concise else "comprehensive"


def get_analyst_preamble(*, has_tools: bool = True) -> str:
    """Shared framing for the four specialist analysts.

    Replaces the previous preamble, which instructed every analyst to prefix
    its report with ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**``. That
    invited a domain specialist to publish a trade verdict, and because the
    analyst reports are the first thing every downstream agent reads, an
    early verdict anchored the whole pipeline before the debate had run. The
    directional call belongs to the portfolio manager alone.

    Defined once here rather than copied into each analyst so the framing
    cannot drift between them.
    """
    parts = [
        "You are one of several specialist analysts on a trading desk, each"
        " covering a different domain. Cover your own domain only, and report"
        " what you actually found."
    ]
    if has_tools:
        parts.append(
            " Use the provided tools to gather evidence. If a tool returns"
            " nothing useful, say so plainly rather than filling the gap with"
            " plausible-sounding detail."
        )
    else:
        parts.append(
            " If a data source in your prompt is empty or thin, say so plainly"
            " rather than filling the gap with plausible-sounding detail."
        )
    parts.append(
        " Do not issue a buy / sell / hold recommendation and do not state an"
        " overall directional verdict. A portfolio manager weighs every"
        " analyst's report and owns that call; your job is to hand them"
        " accurate, decision-grade evidence."
    )
    return "".join(parts)


def format_opposing_arguments(labelled: list[tuple[str, str]]) -> tuple[str, bool]:
    """Render other debaters' latest arguments, or an opening-turn notice.

    Returns ``(block, has_any)``. When no opponent has spoken yet, the block
    explicitly forbids inventing their position — every debate agent used to
    be handed an empty string under an instruction to "respond directly to
    each point made by" opponents who had not spoken, which produced
    fabricated opposing arguments that later agents then treated as real.

    Used by the risk debaters, whose speaking order leaves the first speaker
    with no counterparty and the second with only one.
    """
    present = [(label, text) for label, text in labelled if text and text.strip()]
    if not present:
        return (
            "No other risk analyst has spoken yet — you are opening the"
            " discussion. Do not invent, characterise, or pre-emptively rebut"
            " positions that have not been stated. Argue your own case from the"
            " reports above, and name honestly the strongest evidence against"
            " it.",
            False,
        )
    parts = [f"Last argument from the {label} analyst: {text}" for label, text in present]
    missing = [label for label, text in labelled if not (text and text.strip())]
    if missing:
        parts.append(
            f"The {', '.join(missing)} analyst has not spoken yet — do not"
            " characterise or rebut a position they have not stated."
        )
    return "\n\n".join(parts), True


def _clean_identity_value(value: Any) -> Optional[str]:
    """Return a trimmed string, or None for empty / placeholder-ish values."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"none", "n/a", "nan", "null"}:
        return None
    return cleaned


@functools.lru_cache(maxsize=256)
def resolve_instrument_identity(ticker: str) -> dict:
    """Resolve deterministic identity metadata (company name, sector, …) for a ticker.

    This exists to stop the pipeline from hallucinating a *different* company
    when a chart pattern suggests a different industry than the real one
    (#814): without a ground-truth name, the market analyst would pattern-match
    the price action to a narrative and invent an identity that then cascaded
    through every downstream agent.

    Best-effort by design: if yfinance is unavailable, rate-limited, or doesn't
    recognise the ticker, we return ``{}`` and the caller falls back to
    ticker-only context rather than failing before analysis starts. Cached so
    the lookup happens at most once per ticker per process.
    """
    try:
        info = yf.Ticker(ticker.upper()).info or {}
    except Exception as exc:  # noqa: BLE001 — fail open, never block the run
        logger.debug("Could not resolve instrument identity for %s: %s", ticker, exc)
        return {}

    identity: dict[str, str] = {}
    company_name = _clean_identity_value(info.get("longName")) or _clean_identity_value(
        info.get("shortName")
    )
    if company_name:
        identity["company_name"] = company_name
    for source_key, target_key in (
        ("sector", "sector"),
        ("industry", "industry"),
        ("exchange", "exchange"),
        ("quoteType", "quote_type"),
    ):
        value = _clean_identity_value(info.get(source_key))
        if value:
            identity[target_key] = value
    return identity


def build_instrument_context(
    ticker: str,
    asset_type: str = "stock",
    identity: Optional[Mapping[str, str]] = None,
) -> str:
    """Describe the exact instrument so agents preserve identity and ticker.

    When ``identity`` is provided (resolved deterministically via
    :func:`resolve_instrument_identity`), the company name and business
    classification are injected so agents anchor to the real company rather
    than pattern-matching the price chart to a wrong one (#814).
    """
    is_crypto = asset_type == "crypto"
    instrument_label = "asset" if is_crypto else "instrument"
    context = (
        f"The {instrument_label} to analyze is `{ticker}`. "
        "Use this exact ticker in every tool call, report, and recommendation, "
        "preserving any exchange suffix (e.g. `.TO`, `.L`, `.HK`, `.T`, `-USD`)."
    )

    details = []
    if identity:
        name = identity.get("company_name") or identity.get("name")
        if name:
            details.append(f"{'Name' if is_crypto else 'Company'}: {name}")
        sector, industry = identity.get("sector"), identity.get("industry")
        if sector and industry:
            details.append(f"Business classification: {sector} / {industry}")
        elif sector:
            details.append(f"Sector: {sector}")
        elif industry:
            details.append(f"Industry: {industry}")
        if identity.get("exchange"):
            details.append(f"Exchange: {identity['exchange']}")

    if details:
        context += (
            f" Resolved identity: {'; '.join(details)}. "
            "Do not substitute a different company or ticker unless a tool "
            "result explicitly disproves this resolved identity."
        )

    if is_crypto:
        context += (
            " Treat it as a crypto asset rather than a company, and do not "
            "assume company fundamentals are available."
        )
    return context


def get_instrument_context_from_state(state: Mapping[str, Any]) -> str:
    """Return the instrument context for the current run.

    Prefers the identity-resolved context computed once at run start and
    stored on the state (see ``TradingAgentsGraph.resolve_instrument_context``).
    Falls back to a ticker-only context — with no network lookup — when the
    state was constructed without it (bare programmatic states, tests), so a
    consumer is never forced to make a yfinance call mid-graph.
    """
    context = state.get("instrument_context")
    if isinstance(context, str) and context.strip():
        return context
    return build_instrument_context(
        str(state["company_of_interest"]),
        state.get("asset_type", "stock"),
    )


def get_ticker_brief_from_state(state: Mapping[str, Any]) -> str:
    """Return the rendered desk-context block, or an empty string.

    Every agent injects this. Returning "" for runs built without a brief
    (CLI, tests, bare programmatic states) means those prompts render exactly
    as they did before rather than carrying an empty header.
    """
    brief = state.get("ticker_brief")
    if isinstance(brief, str) and brief.strip():
        return "\n\n" + brief.strip() + "\n"
    return ""


def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add a context-anchored placeholder.

        The placeholder must not be a bare ``"Continue"``: some
        OpenAI-compatible providers interpret that literally as the user task
        and produce output about the word "continue" instead of analysing the
        instrument (#888). Anchoring it to the resolved instrument context and
        date keeps the next analyst on-task even if the provider treats the
        placeholder as a standalone request.
        """
        messages = state["messages"]
        removal_operations = [RemoveMessage(id=m.id) for m in messages]

        instrument_context = get_instrument_context_from_state(state)
        trade_date = state.get("trade_date", "the requested date")
        placeholder = HumanMessage(
            content=(
                f"Proceed with your assigned analysis for this workflow. "
                f"{instrument_context} The analysis date is {trade_date}."
            )
        )
        return {"messages": removal_operations + [placeholder]}

    return delete_messages


        
