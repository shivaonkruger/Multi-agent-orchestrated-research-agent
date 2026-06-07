"""Builds the LangGraph StateGraph: shared state, supervisor node, and edges.

Graph shape:

    START -> supervisor -> (market_analyst | financial_profiler | competitive_mapper | END)
                 ^                                |
                 |________________________________|

The supervisor runs after every agent and decides where to go next, using a
structured-output LLM call so it can only pick a valid node name -- never a
hallucinated one.
"""

import os
from typing import TypedDict, Annotated, Literal

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage, SystemMessage

from agents.market_analyst import market_analyst_node
from agents.financial_profiler import financial_profiler_node
from agents.competitive_mapper import competitive_mapper_node

MAX_ITERATIONS = 6


# --- Shared state schema, exactly as specified ---
class AgentState(TypedDict):
    company_name: str
    messages: Annotated[list, add_messages]
    market_analysis: str
    financial_profile: str
    competitive_map: str
    current_agent: str
    agent_reasoning: dict        # supervisor's reasoning string keyed by routing step
    iteration: int
    route_taken: list[str]       # every node name appended in order of execution


# --- Structured output schema for the supervisor's routing decision ---
# Using a Pydantic model with Literal forces the LLM into one of these exact
# strings -- it cannot return a node name that doesn't exist.
class RouteDecision(BaseModel):
    next_agent: Literal["market_analyst", "financial_profiler", "competitive_mapper", "FINISH"] = Field(
        description="Which node to run next, or FINISH if analysis is complete."
    )
    reasoning: str = Field(
        description="One or two sentences explaining why this is the right next step."
    )


def _truncate(text: str, max_chars: int = 400) -> str:
    """Shorten agent output to at most `max_chars` characters for the prompt."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def supervisor_node(state: AgentState) -> dict:
    """Decide which agent should run next, based on what has run so far."""

    iteration = state.get("iteration", 0) + 1
    route_taken = state.get("route_taken", [])
    agent_reasoning = dict(state.get("agent_reasoning", {}))

    # --- Hard cap: stop looping no matter what the LLM says ---
    if iteration > MAX_ITERATIONS:
        agent_reasoning[f"step_{iteration}"] = "Hit the iteration cap -- forcing FINISH."
        agent_reasoning["routing_decision"] = "FINISH"
        return {
            "current_agent": "supervisor",
            "iteration": iteration,
            "agent_reasoning": agent_reasoning,
            "route_taken": route_taken + ["supervisor"],
        }

    # --- Always start with the Market Analyst ---
    agents_run = [name for name in route_taken if name != "supervisor"]
    if not agents_run:
        agent_reasoning[f"step_{iteration}"] = "Nothing has run yet -- always start with the Market Analyst."
        agent_reasoning["routing_decision"] = "market_analyst"
        return {
            "current_agent": "supervisor",
            "iteration": iteration,
            "agent_reasoning": agent_reasoning,
            "route_taken": route_taken + ["supervisor"],
        }

    # --- Otherwise, ask the LLM to pick the next step (with structured output) ---
    llm = ChatCerebras(
        model="gpt-oss-120b",
        api_key=os.environ["Cerebras_API_KEY"],
        temperature=0,  # routing must be deterministic
    )
    structured_llm = llm.with_structured_output(RouteDecision)

    # Show the supervisor exactly which agents ran and a truncated peek at
    # what each one produced, so its decision is grounded in real results.
    summary_lines = []
    if "market_analyst" in agents_run:
        summary_lines.append(f"- Market Analyst ran. Output: {_truncate(state.get('market_analysis', ''))}")
    if "financial_profiler" in agents_run:
        summary_lines.append(f"- Financial Profiler ran. Output: {_truncate(state.get('financial_profile', ''))}")
    if "competitive_mapper" in agents_run:
        summary_lines.append(f"- Competitive Mapper ran. Output: {_truncate(state.get('competitive_map', ''))}")
    progress_summary = "\n".join(summary_lines)

    system_prompt = (
        "You are the supervisor of a competitive intelligence team with three agents: "
        "market_analyst, financial_profiler, and competitive_mapper. "
        "Routing rules you MUST follow:\n"
        "1. After market_analyst runs: route to financial_profiler ONLY if the market "
        "analysis shows signs the company is publicly traded or has notable funding/"
        "investment activity. Otherwise route directly to competitive_mapper.\n"
        "2. After financial_profiler runs: always route to competitive_mapper.\n"
        "3. After competitive_mapper runs: always FINISH.\n"
        "Pick exactly one next_agent value and explain your reasoning briefly."
    )
    user_prompt = (
        f"Company: {state['company_name']}\n"
        f"Agents that have already run, in order: {agents_run}\n\n"
        f"What each agent produced (truncated to 400 characters):\n{progress_summary}\n\n"
        f"What should run next?"
    )

    decision = structured_llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    agent_reasoning[f"step_{iteration}"] = decision.reasoning
    agent_reasoning["routing_decision"] = decision.next_agent

    return {
        "current_agent": "supervisor",
        "iteration": iteration,
        "agent_reasoning": agent_reasoning,
        "route_taken": route_taken + ["supervisor"],
    }


def _route_after_supervisor(state: AgentState) -> str:
    """Read the supervisor's stored decision and translate it into an edge name."""
    decision = state.get("agent_reasoning", {}).get("routing_decision", "FINISH")
    if decision == "FINISH":
        return "FINISH"
    return decision


def build_graph():
    """Assemble and compile the StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("market_analyst", market_analyst_node)
    builder.add_node("financial_profiler", financial_profiler_node)
    builder.add_node("competitive_mapper", competitive_mapper_node)

    # Always start at the supervisor so it can decide the first move
    builder.add_edge(START, "supervisor")

    # The supervisor's decision routes to exactly one of these destinations
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            "market_analyst": "market_analyst",
            "financial_profiler": "financial_profiler",
            "competitive_mapper": "competitive_mapper",
            "FINISH": END,
        },
    )

    # Every agent hands control back to the supervisor when it's done
    builder.add_edge("market_analyst", "supervisor")
    builder.add_edge("financial_profiler", "supervisor")
    builder.add_edge("competitive_mapper", "supervisor")

    return builder.compile()


# Compile once at import time -- app.py imports this directly
graph = build_graph()
