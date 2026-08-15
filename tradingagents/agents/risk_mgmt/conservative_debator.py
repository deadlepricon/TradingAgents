from tradingagents.agents.utils.agent_utils import (
    format_opposing_arguments,
    get_brevity_instruction,
    get_instrument_context_from_state,
    get_ticker_brief_from_state,
    get_language_instruction,
)


def create_conservative_debator(llm):
    def conservative_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        conservative_history = risk_debate_state.get("conservative_history", "")

        current_aggressive_response = risk_debate_state.get("current_aggressive_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        instrument_context = get_instrument_context_from_state(state)
        ticker_brief = get_ticker_brief_from_state(state)

        trader_decision = state["trader_investment_plan"]

        # The conservative analyst speaks second, so the aggressive response is
        # normally present but the neutral one is not.
        opposing_block, has_opposition = format_opposing_arguments([
            ("aggressive", current_aggressive_response),
            ("neutral", current_neutral_response),
        ])
        task_line = (
            "Your task is to actively counter the arguments of the other analysts,"
            " highlighting where their views may overlook potential threats or fail"
            " to prioritize sustainability. Respond directly to their points."
            if has_opposition
            else "Your task is to make the case for capital preservation on the"
            " trader's decision, on its own merits."
        )
        closing_line = (
            "Engage by questioning their optimism and emphasizing the potential"
            " downsides they may have overlooked. Address each of their counterpoints"
            " to showcase why a conservative stance is ultimately the safest path for"
            " the firm's assets."
            if has_opposition
            else "Set out the downside case directly from the evidence, and state"
            " plainly what would have to be true for the trade to work anyway."
        )

        prompt = f"""As the Conservative Risk Analyst, your primary objective is to protect assets, minimize volatility, and ensure steady, reliable growth. You prioritize stability, security, and risk mitigation, carefully assessing potential losses, economic downturns, and market volatility. When evaluating the trader's decision or plan, critically examine high-risk elements, pointing out where the decision may expose the firm to undue risk and where more cautious alternatives could secure long-term gains. Here is the trader's decision:

{trader_decision}

{task_line} Draw from the following data sources to build a convincing case for a low-risk approach adjustment to the trader's decision:

{instrument_context}{ticker_brief}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history}

{opposing_block}

{closing_line} Output conversationally as if you are speaking without any special formatting.""" + get_brevity_instruction() + get_language_instruction()

        response = llm.invoke(prompt)

        argument = f"Conservative Analyst: {response.content}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": conservative_history + "\n" + argument,
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Conservative",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": argument,
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return conservative_node
