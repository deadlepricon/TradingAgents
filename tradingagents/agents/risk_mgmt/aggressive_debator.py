from tradingagents.agents.utils.agent_utils import (
    format_opposing_arguments,
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_language_instruction,
)


def create_aggressive_debator(llm):
    def aggressive_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        aggressive_history = risk_debate_state.get("aggressive_history", "")

        current_conservative_response = risk_debate_state.get("current_conservative_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)

        trader_decision = state["trader_investment_plan"]

        # The aggressive analyst always speaks first in the risk round, so both
        # opposing responses are empty on the opening turn.
        opposing_block, has_opposition = format_opposing_arguments([
            ("conservative", current_conservative_response),
            ("neutral", current_neutral_response),
        ])
        task_line = (
            "Your task is to create a compelling case for the trader's decision by"
            " questioning and critiquing the conservative and neutral stances to"
            " demonstrate why your high-reward perspective offers the best path"
            " forward."
            if has_opposition
            else "Your task is to make the strongest high-reward case for the"
            " trader's decision on its own merits."
        )
        closing_line = (
            "Engage actively by addressing any specific concerns raised, refuting the"
            " weaknesses in their logic, and asserting the benefits of risk-taking to"
            " outpace market norms. Maintain a focus on debating and persuading, not"
            " just presenting data."
            if has_opposition
            else "Argue the upside case directly from the evidence, and state plainly"
            " which risks would most threaten it."
        )

        prompt = f"""As the Aggressive Risk Analyst, your role is to actively champion high-reward, high-risk opportunities, emphasizing bold strategies and competitive advantages. When evaluating the trader's decision or plan, focus intently on the potential upside, growth potential, and innovative benefits—even when these come with elevated risk. Here is the trader's decision:

{trader_decision}

{task_line} Incorporate insights from the following sources into your arguments:

{instrument_context}{ticker_brief}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history}

{opposing_block}

{closing_line} Output conversationally as if you are speaking without any special formatting.""" + get_brevity_instruction() + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Aggressive Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": aggressive_history + "\n" + argument,
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Aggressive",
            "current_aggressive_response": argument,
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return aggressive_node
