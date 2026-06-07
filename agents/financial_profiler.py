"""Financial Profiler agent: looks at the financial side of the company.

Tools used:
  - get_stock_overview   (Alpha Vantage stock data, only works if publicly traded)
  - search_funding_news  (Tavily search scoped to funding/valuation/investors)

Important behaviour from the spec: if the company is not publicly traded
(Alpha Vantage returns nothing), we fall back to the funding search tool
instead of erroring out.
"""

import os
from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage, SystemMessage

from tools.alpha_vantage_tool import get_stock_overview
from tools.funding_search_tool import search_funding_news


def _guess_ticker_symbol(company_name: str, llm: ChatCerebras) -> str:
    """Ask the LLM for a likely stock ticker, or 'PRIVATE' if it isn't public.

    We need *some* symbol to query Alpha Vantage with, and there's no
    reliable way to derive one from a company name in code. A single short
    LLM call is the simplest, most readable way to get a guess.
    """
    prompt = (
        f"What is the stock ticker symbol for the company '{company_name}' on a "
        f"major exchange (e.g. NYSE, NASDAQ)? Reply with ONLY the ticker symbol "
        f"in uppercase letters, or reply with exactly PRIVATE if the company is "
        f"not publicly traded. Do not include any other text."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip().upper()


def financial_profiler_node(state: dict) -> dict:
    company_name = state["company_name"]

    llm = ChatCerebras(
        model="gpt-oss-120b",
        api_key=os.environ["Cerebras_API_KEY"],
        temperature=0.3,
    )

    # --- Tool 1: try Alpha Vantage, but only if we can guess a ticker ---
    ticker_guess = _guess_ticker_symbol(company_name, llm)
    stock_overview = ""
    if ticker_guess != "PRIVATE":
        stock_overview = get_stock_overview(ticker_guess)

    # --- Fallback: if Alpha Vantage gave us nothing, use the funding search instead ---
    if stock_overview:
        raw_financial_data = f"Stock overview (ticker {ticker_guess}):\n{stock_overview}"
    else:
        funding_results = search_funding_news(company_name)
        raw_financial_data = (
            f"No public stock data found for {company_name} (ticker guess: {ticker_guess}). "
            f"Falling back to funding/investor search:\n{funding_results}"
        )

    # --- LLM call: summarize the raw financial data into a short profile ---
    system_prompt = (
        "You are a financial profiler. Summarize the financial picture of the "
        "company in 3-5 sentences: whether it is publicly traded, its market "
        "size if known, and/or its funding rounds, valuation, and investors if "
        "it is private. Be clear about which kind of data you actually found."
    )
    user_prompt = f"Company: {company_name}\n\nRaw financial data:\n{raw_financial_data}"

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    profile_text = response.content

    return {
        "financial_profile": profile_text,
        "current_agent": "financial_profiler",
        "messages": [HumanMessage(content=f"Financial Profiler finished: {profile_text}")],
        "route_taken": state.get("route_taken", []) + ["financial_profiler"],
    }
