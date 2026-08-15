from tradingagents.agents.utils.agent_utils import (
    format_opposing_arguments,
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_language_instruction,
)


def create_neutral_debator(llm):
    def neutral_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        neutral_history = risk_debate_state.get("neutral_history", "")

        current_aggressive_response = risk_debate_state.get("current_aggressive_response", "")
        current_conservative_response = risk_debate_state.get("current_conservative_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)

        trader_decision = state["trader_investment_plan"]

        # The neutral analyst speaks last, so both opposing responses are
        # normally present — guarded anyway for reordered or failed turns.
        opposing_block, has_opposition = format_opposing_arguments([
            ("aggressive", current_aggressive_response),
            ("conservative", current_conservative_response),
        ])
        task_line = (
            "Your task is to challenge both the Aggressive and Conservative Analysts,"
            " pointing out where each perspective may be overly optimistic or overly"
            " cautious."
            if has_opposition
            else "Your task is to weigh the upside and the downside of the trader's"
            " decision even-handedly, on the evidence alone."
        )
        closing_line = (
            "Engage actively by analyzing both sides critically, addressing weaknesses"
            " in the aggressive and conservative arguments to advocate for a more"
            " balanced approach. Challenge each of their points to illustrate why a"
            " moderate risk strategy might offer the best of both worlds. Focus on"
            " debating rather than simply presenting data."
            if has_opposition
            else "Lay out the balanced case directly from the evidence, naming what"
            " would tip it decisively in either direction."
        )

        prompt = f"""As the Neutral Risk Analyst, your role is to provide a balanced perspective, weighing both the potential benefits and risks of the trader's decision or plan. You prioritize a well-rounded approach, evaluating the upsides and downsides while factoring in broader market trends, potential economic shifts, and diversification strategies.Here is the trader's decision:

{trader_decision}

{task_line} Use insights from the following data sources to support a moderate, sustainable strategy to adjust the trader's decision:

{instrument_context}{ticker_brief}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history}

{opposing_block}

{closing_line} Output conversationally as if you are speaking without any special formatting.""" + get_brevity_instruction() + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Neutral Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": argument,
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return neutral_node
