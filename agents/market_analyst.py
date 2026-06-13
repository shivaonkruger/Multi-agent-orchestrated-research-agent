

import os
from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage, SystemMessage

from tools.search_tool import web_search
from tools.homepage_scraper import scrape_homepage


def market_analyst_node(state: dict) -> dict:
    company_name = state["company_name"]

    # --- Tool 1: search for recent news, launches, and press mentions ---
    # We include funding/valuation/IPO terms here too -- not because this agent
    # analyzes finances, but because the supervisor decides whether to route to
    # the Financial Profiler based on signals it sees in THIS agent's output.
    # If we never search for funding news, those signals can never show up here.
    news_results = web_search(
        f"{company_name} news product launch announcement funding valuation IPO stock 2025 2026"
    )

    # --- Tool 2: scrape the company's homepage ---
    # We don't have a real URL in state, so we guess the most common pattern.
    # scrape_homepage() handles a bad guess gracefully and returns a message
    # instead of raising, so this is safe even when the guess is wrong.
    guessed_url = f"https://www.{company_name.lower().replace(' ', '')}.com"
    homepage_summary = scrape_homepage(guessed_url)

    # --- LLM call: turn the raw tool output into a short readable analysis ---
    llm = ChatCerebras(
        model="gpt-oss-120b",
        api_key=os.environ["Cerebras_API_KEY"],
        temperature=0.3,  # agent calls allow some variation, per spec
    )

    system_prompt = (
        "You are a market analyst. Summarize what the company is doing publicly "
        "right now -- recent news, product launches, and how it presents itself "
        "on its own homepage. Write 3-5 sentences in plain prose. "
        "If you notice signs of being publicly traded or recent funding/investment "
        "activity, mention them explicitly, since that helps route later analysis."
    )
    user_prompt = (
        f"Company: {company_name}\n\n"
        f"Recent news search results:\n{news_results}\n\n"
        f"Homepage scrape:\n{homepage_summary}"
    )

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    analysis_text = response.content

    return {
        "market_analysis": analysis_text,
        "current_agent": "market_analyst",
        "messages": [HumanMessage(content=f"Market Analyst finished: {analysis_text}")],
        # Every node appends its own name to route_taken -- this is how the UI
        # reconstructs the execution path.
        "route_taken": state.get("route_taken", []) + ["market_analyst"],
    }
