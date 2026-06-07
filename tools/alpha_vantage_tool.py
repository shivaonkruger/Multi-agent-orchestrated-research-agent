"""Pulls a stock "overview" from the free Alpha Vantage API.

Alpha Vantage's OVERVIEW endpoint returns fundamental data (market cap,
exchange, sector, etc.) for a ticker symbol. The free tier only needs an
API key in the query string -- no auth headers required.
"""

import os
import requests

ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


def get_stock_overview(ticker_symbol: str) -> str:
    """Fetch company overview data for `ticker_symbol`.

    Returns an empty string if the company is not publicly traded (Alpha
    Vantage returns an empty JSON object `{}` for unknown/private symbols).
    The caller is expected to fall back to the funding search tool when this
    comes back empty -- that fallback logic lives in the Financial Profiler
    agent, not here, so this tool stays a simple "fetch and report" function.
    """
    params = {
        "function": "OVERVIEW",
        "symbol": ticker_symbol,
        "apikey": os.environ["ALPHAVANTAGE_API_KEY"],
    }

    try:
        response = requests.get(ALPHA_VANTAGE_URL, params=params, timeout=10.0)
        response.raise_for_status()
        data = response.json()
    except Exception as error:
        # Network/parsing problems -- treat the same as "no data" so the
        # agent can gracefully fall back to the funding search tool.
        return ""

    # Alpha Vantage returns {} (or a dict missing "Symbol") for unknown tickers
    if not data or "Symbol" not in data:
        return ""

    # Pull out the handful of fields that matter most for a quick financial snapshot
    name = data.get("Name", ticker_symbol)
    exchange = data.get("Exchange", "Unknown exchange")
    sector = data.get("Sector", "Unknown sector")
    market_cap = data.get("MarketCapitalization", "Unknown market cap")
    description = data.get("Description", "")

    return (
        f"{name} is listed on {exchange} (sector: {sector}).\n"
        f"Market capitalization: {market_cap}\n"
        f"Description: {description}"
    )
