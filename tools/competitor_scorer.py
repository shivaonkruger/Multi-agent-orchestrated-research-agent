"""Scores a list of competitor names by a simple "web presence" heuristic.

The heuristic is intentionally simple, as requested: run one search per
competitor and use the number of results Tavily returns as a rough proxy
for how much web presence that competitor has. This is not a rigorous
metric -- it is a quick relative signal, nothing more.
"""

from tools.search_tool import web_search


def score_competitors(competitor_names: list[str]) -> str:
    """Run one search per competitor and report a result-count-based score.

    Returns a readable, ranked text block like:
        1. CompetitorA -- presence score: 5
        2. CompetitorB -- presence score: 3
    """
    if not competitor_names:
        return "No competitor names were provided to score."

    scores = {}
    for name in competitor_names:
        # Count how many lines come back from a plain search about this competitor.
        # Each line in web_search's output corresponds to one search result,
        # so the line count is our "result count" heuristic.
        results_text = web_search(f"{name} company news products", max_results=10)
        if results_text == "No search results found.":
            scores[name] = 0
        else:
            scores[name] = len(results_text.strip().split("\n"))

    # Sort competitors by score, highest presence first
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)

    lines = [f"{i + 1}. {name} -- presence score: {score}" for i, (name, score) in enumerate(ranked)]
    return "\n".join(lines)
