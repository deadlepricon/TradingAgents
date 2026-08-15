from tradingagents.agents.utils.agent_utils import (
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_language_instruction,
)


def create_bull_researcher(llm):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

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

        # On the opening turn there is no bear argument yet — the bull always
        # speaks first. Asking it to "refute the bear's concerns" against an
        # empty string pressured the model into inventing a bear case and then
        # knocking it down, which read as a debate but carried no information.
        has_bear_argument = bool(current_response.strip())
        if has_bear_argument:
            rebuttal_bullet = (
                "\n- Bear Counterpoints: Critically analyze the bear argument with"
                " specific data and sound reasoning, addressing concerns thoroughly"
                " and showing why the bull perspective holds stronger merit."
                "\n- Engagement: Present your argument in a conversational style,"
                " engaging directly with the bear analyst's points and debating"
                " effectively rather than just listing data."
            )
            opposing_section = f"Last bear argument: {current_response}"
            closing = (
                "Use this information to deliver a compelling bull argument, refute"
                " the bear's concerns, and engage in a dynamic debate that"
                " demonstrates the strengths of the bull position."
            )
        else:
            rebuttal_bullet = (
                "\n- Engagement: Write conversationally, as if opening the discussion"
                " to a colleague."
            )
            opposing_section = (
                "The bear analyst has not spoken yet — you are opening the debate."
                " Do not invent, characterise, or pre-emptively rebut bear arguments"
                " that have not been made. State the bull case on its own merits and"
                " name honestly the strongest evidence that cuts against it."
            )
            closing = (
                "Deliver the opening bull argument, grounded only in the reports"
                " above."
            )

        prompt = f"""You are a Bull Analyst advocating for investing in the {target_label}. Your task is to build a strong, evidence-based case emphasizing growth potential, competitive advantages, and positive market indicators.

Key points to focus on:
- Growth Potential: Highlight the company's market opportunities, revenue projections, and scalability.
- Competitive Advantages: Emphasize factors like unique products, strong branding, or dominant market positioning.
- Positive Indicators: Use financial health, industry trends, and recent positive news as evidence.{rebuttal_bullet}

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

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
