"""Competitive Mapper agent: figures out who the competitors are.

Tools used:
  - web_search        (Tavily search scoped to competitor-discovery queries)
  - score_competitors (custom heuristic scorer based on search result counts)

We need a list of competitor *names* before we can score them, and search
results come back as free text -- so we use one small LLM call to pull a
clean name list out of the search text before handing it to the scorer.
"""

import os
from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage, SystemMessage

from tools.search_tool import web_search
from tools.competitor_scorer import score_competitors


def _extract_competitor_names(company_name: str, search_text: str, llm: ChatCerebras) -> list[str]:
    """Ask the LLM to pull a short list of competitor names out of search text.

    We ask for a simple comma-separated line so parsing stays trivial --
    no JSON parsing needed for what is fundamentally a short list of names.
    """
    prompt = (
        f"Here are search results about competitors of '{company_name}':\n\n{search_text}\n\n"
        f"List up to 5 distinct competitor company names mentioned above. "
        f"Reply with ONLY the names, separated by commas, and nothing else. "
        f"Do not include '{company_name}' itself in the list."
    )
    response = llm.invoke([HumanMessage(content=prompt)])

    # Split on commas and clean up whitespace; drop any empty entries
    names = [name.strip() for name in response.content.split(",")]
    return [name for name in names if name]


def competitive_mapper_node(state: dict) -> dict:
    company_name = state["company_name"]

    llm = ChatCerebras(
        model="gpt-oss-120b",
        api_key=os.environ["Cerebras_API_KEY"],
        temperature=0.3,
    )

    # --- Tool 1: search for competitor-discovery content ---
    competitor_search_results = web_search(
        f"{company_name} top competitors alternatives comparison"
    )

    # Pull clean competitor names out of the raw search text
    competitor_names = _extract_competitor_names(company_name, competitor_search_results, llm)

    # --- Tool 2: score each competitor by web-presence heuristic ---
    competitor_scores = score_competitors(competitor_names)

    # --- LLM call: write up the final competitive map ---
    system_prompt = (
        "You are a competitive analyst. Using the competitor list and their "
        "rough web-presence scores, write a short competitive map: who the "
        "main competitors are and how they seem to compare in visibility. "
        "3-5 sentences, plain prose."
    )
    user_prompt = (
        f"Company: {company_name}\n\n"
        f"Competitor search results:\n{competitor_search_results}\n\n"
        f"Competitor presence scores:\n{competitor_scores}"
    )

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    map_text = response.content

    return {
        "competitive_map": map_text,
        "current_agent": "competitive_mapper",
        "messages": [HumanMessage(content=f"Competitive Mapper finished: {map_text}")],
        "route_taken": state.get("route_taken", []) + ["competitive_mapper"],
    }
