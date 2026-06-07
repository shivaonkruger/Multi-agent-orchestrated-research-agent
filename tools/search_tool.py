"""A thin wrapper around Tavily web search.

We keep this as a plain function (not a LangChain @tool) because our agents
call tools directly in code -- they are not LLM-driven tool-calling agents.
This keeps the call path easy to follow: agent -> function -> API.
"""

import os
from tavily import TavilyClient

# Lazily-created client. This allows imports to succeed when the env var
# isn't set (so the app can show an informative error instead of a Traceback).
_client = None


def _ensure_client() -> None:
    """Ensure `_client` is initialized, raising a clear error if the key is missing."""
    global _client
    if _client is not None:
        return

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY environment variable is not set.\n"
            "Set it and restart the app. Example (PowerShell): $env:TAVILY_API_KEY=\"your_key_here\"\n"
            "Or create a .env file with: TAVILY_API_KEY=your_key_here"
        )

    _client = TavilyClient(api_key=api_key)


def web_search(query: str, max_results: int = 5) -> str:
    """Run a Tavily search and return the results as one readable text block.

    We flatten the results into a single string (title + snippet per result)
    because that is the easiest format to hand to an LLM in a prompt.
    """
    _ensure_client()
    response = _client.search(query=query, max_results=max_results)

    # Tavily returns a dict with a "results" list of {title, content, url, ...}
    lines = []
    for result in response.get("results", []):
        title = result.get("title", "")
        snippet = result.get("content", "")
        lines.append(f"- {title}: {snippet}")

    if not lines:
        return "No search results found."

    return "\n".join(lines)
