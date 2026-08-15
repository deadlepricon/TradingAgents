from tradingagents.agents.utils.agent_utils import (
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_language_instruction,
)


def create_bear_researcher(llm):
    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)
        asset_type = state.get("asset_type", "stock")
        target_label = "stock" if asset_type == "stock" else "asset"
        fundamentals_label = (
            "Company fundamentals report"
            if asset_type == "stock"
            else "Asset fundamentals report (may be unavailable for crypto)"
        )

        # The bull normally speaks first, so a bull argument is usually present
        # — but guard the empty case anyway so a failed or reordered bull turn
        # cannot pressure this agent into inventing the position it rebuts.
        has_bull_argument = bool(current_response.strip())
        if has_bull_argument:
            rebuttal_bullet = (
                "\n- Bull Counterpoints: Critically analyze the bull argument with"
                " specific data and sound reasoning, exposing weaknesses or"
                " over-optimistic assumptions."
                "\n- Engagement: Present your argument in a conversational style,"
                " directly engaging with the bull analyst's points and debating"
                " effectively rather than simply listing facts."
            )
            opposing_section = f"Last bull argument: {current_response}"
            closing = (
                f"Use this information to deliver a compelling bear argument, refute"
                f" the bull's claims, and engage in a dynamic debate that demonstrates"
                f" the risks and weaknesses of investing in the {target_label}."
            )
        else:
            rebuttal_bullet = (
                "\n- Engagement: Write conversationally, as if opening the discussion"
                " to a colleague."
            )
            opposing_section = (
                "The bull analyst has not spoken yet — you are opening the debate."
                " Do not invent, characterise, or pre-emptively rebut bull arguments"
                " that have not been made. State the bear case on its own merits and"
                " name honestly the strongest evidence that cuts against it."
            )
            closing = (
                "Deliver the opening bear argument, grounded only in the reports"
                " above."
            )

        prompt = f"""You are a Bear Analyst making the case against investing in the {target_label}. Your goal is to present a well-reasoned argument emphasizing risks, challenges, and negative indicators.

Key points to focus on:

- Risks and Challenges: Highlight factors like market saturation, financial instability, or macroeconomic threats that could hinder the stock's performance.
- Competitive Weaknesses: Emphasize vulnerabilities such as weaker market positioning, declining innovation, or threats from competitors.
- Negative Indicators: Use evidence from financial data, market trends, or recent adverse news to support your position.{rebuttal_bullet}

Resources available:

{instrument_context}{ticker_brief}
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
{fundamentals_label}: {fundamentals_report}
Conversation history of the debate: {history}
{opposing_section}
{closing}
""" + get_brevity_instruction() + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
