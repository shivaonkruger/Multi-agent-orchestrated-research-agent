"""A Tavily search that is pre-scoped to funding/valuation/investor topics.

This is just `web_search` from search_tool.py with a query template baked
in. Keeping it as its own small function (rather than letting the agent
build the query string itself) means the "funding-specific" search phrasing
lives in exactly one place.
"""

from tools.search_tool import web_search


def search_funding_news(company_name: str) -> str:
    """Search specifically for funding rounds, valuation, and investor news."""
    query = (
        f"{company_name} funding round valuation investors venture capital "
        f"raised million billion"
    )
    return web_search(query, max_results=5)
