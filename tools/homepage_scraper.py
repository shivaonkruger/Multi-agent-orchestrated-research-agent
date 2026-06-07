"""Fetches a company's homepage and pulls out the headline + description.

Uses httpx to download the page and BeautifulSoup to parse it. We only grab
a couple of simple, commonly-present elements -- this is meant to give the
Market Analyst a quick taste of how the company presents itself, not a full
scrape of the site.
"""

import httpx
from bs4 import BeautifulSoup


def scrape_homepage(url: str) -> str:
    """Download `url` and return its main headline and meta description.

    Returns a short human-readable summary string. If anything goes wrong
    (bad URL, network error, no matching tags) we return a message saying so
    instead of raising -- a failed scrape should not crash the agent.
    """
    try:
        # follow_redirects=True because many company URLs redirect (http -> https, etc.)
        response = httpx.get(url, timeout=10.0, follow_redirects=True)
        response.raise_for_status()
    except Exception as error:
        return f"Could not fetch homepage at {url}: {error}"

    soup = BeautifulSoup(response.text, "html.parser")

    # The "main headline" is usually the first <h1> on the page
    headline_tag = soup.find("h1")
    headline = headline_tag.get_text(strip=True) if headline_tag else "No <h1> headline found"

    # The "description" usually lives in <meta name="description" content="...">
    description_tag = soup.find("meta", attrs={"name": "description"})
    if description_tag and description_tag.get("content"):
        description = description_tag["content"].strip()
    else:
        description = "No meta description found"

    return f"Homepage headline: {headline}\nHomepage description: {description}"
