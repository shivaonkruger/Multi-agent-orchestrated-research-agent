"""Streamlit UI for the competitive intelligence multi-agent system.

This file contains ONLY UI code. It imports the compiled graph from graph.py
and streams it node-by-node, updating:
  - a left-hand "agent status" panel (waiting / active / done)
  - a right-hand output area where each agent's result appears as soon as
    that agent finishes (not after the whole graph finishes)

After the graph finishes, it makes one extra LLM call to synthesize a final
summary, then renders the full execution path at the bottom.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_cerebras import ChatCerebras
from langchain_core.messages import HumanMessage, SystemMessage

from graph import graph

load_dotenv()

st.set_page_config(page_title="Competitive Intelligence Agent", layout="wide")
st.title("AI Competitive Intelligence Analyst")

# --- Static info about each agent: used for both the status cards and the graph ---
AGENT_INFO = {
    "market_analyst": {
        "label": "Market Analyst",
        "description": "Searches recent news and scrapes the homepage for public signals.",
    },
    "financial_profiler": {
        "label": "Financial Profiler",
        "description": "Checks stock data (if public) or searches funding/valuation news.",
    },
    "competitive_mapper": {
        "label": "Competitive Mapper",
        "description": "Finds competitors and scores their relative web presence.",
    },
}

# Maps a node name to the AgentState key holding its output text
OUTPUT_STATE_KEY = {
    "market_analyst": "market_analysis",
    "financial_profiler": "financial_profile",
    "competitive_mapper": "competitive_map",
}


# ---------------------------------------------------------------------------
# Test prompts section -- shown before the main input, as required
# ---------------------------------------------------------------------------
with st.expander("Test prompts -- try these to see different graph paths"):
    st.markdown("**Path A -- Market Analyst -> Competitive Mapper (skips Financial Profiler)**")
    st.code("Basecamp")
    st.caption(
        "Basecamp is bootstrapped with no VC funding and no public listing, so the "
        "supervisor should see no financial signals in the market analysis and route "
        "straight to the Competitive Mapper."
    )

    st.markdown("**Path B -- Full path: Market Analyst -> Financial Profiler -> Competitive Mapper**")
    st.code("Palantir")
    st.caption(
        "Palantir is publicly traded on the NYSE, so Alpha Vantage will return real "
        "stock data and the supervisor should route through the Financial Profiler."
    )

    st.markdown("**Path C -- Ambiguous: tests the supervisor's reasoning**")
    st.code("Notion")
    st.caption(
        "Notion is privately held but heavily VC-funded with visible funding rounds in "
        "the press -- this tests whether the supervisor picks up on those funding "
        "signals in the market analysis and routes to the Financial Profiler or not."
    )


# ---------------------------------------------------------------------------
# Main input
# ---------------------------------------------------------------------------
company_name = st.text_input("Enter a company name to analyze:", value="")
run_clicked = st.button("Run analysis")


# ---------------------------------------------------------------------------
# Rendering helpers (pure functions that build HTML/markdown strings)
# ---------------------------------------------------------------------------
def render_status_panel(statuses: dict) -> str:
    """Build the HTML for all three agent status cards as one block."""
    cards = []
    for node_name, info in AGENT_INFO.items():
        status = statuses[node_name]

        # The active card gets a colored left border + background tint;
        # waiting/done cards stay neutral so the active one stands out.
        if status == "active":
            border = "5px solid #1f77b4"
            background = "#eaf3fb"
        elif status == "done":
            border = "5px solid #2ca02c"
            background = "#eefbea"
        else:  # waiting
            border = "5px solid #cccccc"
            background = "#f7f7f7"

        cards.append(
            f"""
            <div style="border-left: {border}; background-color: {background};
                        padding: 10px 14px; border-radius: 6px; margin-bottom: 10px;">
                <div style="font-weight: 600;">{info['label']}</div>
                <div style="font-size: 0.8em; color: #555; text-transform: uppercase;
                            letter-spacing: 0.05em;">{status}</div>
                <div style="font-size: 0.85em; margin-top: 4px;">{info['description']}</div>
            </div>
            """
        )
    return "\n".join(cards)


def render_path_step(step_name: str) -> str:
    """Build a small colored badge for one step in the execution path."""
    if step_name in ("START", "END"):
        color = "#888888"
        background = "#eeeeee"
    elif step_name == "supervisor":
        color = "#ffffff"
        background = "#1f77b4"
    else:  # one of the three agent nodes
        color = "#ffffff"
        background = "#2ca02c"

    return (
        f"<div style='background-color: {background}; color: {color}; "
        f"padding: 6px 10px; border-radius: 6px; text-align: center; "
        f"font-size: 0.85em;'>{step_name}</div>"
    )


# ---------------------------------------------------------------------------
# Run the graph and render everything live
# ---------------------------------------------------------------------------
if run_clicked and company_name.strip():
    left_col, right_col = st.columns([1, 2])

    with left_col:
        st.subheader("Agent status")
        status_panel_placeholder = st.empty()

    with right_col:
        st.subheader("Agent output")
        # One placeholder per agent so each expander can be filled in independently,
        # in whatever order the agents actually complete.
        output_placeholders = {
            "market_analyst": st.empty(),
            "financial_profiler": st.empty(),
            "competitive_mapper": st.empty(),
        }

    # Track each agent's status locally so we can re-render the panel on every update
    statuses = {node_name: "waiting" for node_name in AGENT_INFO}
    status_panel_placeholder.markdown(render_status_panel(statuses), unsafe_allow_html=True)

    # We rebuild the execution path ourselves from the stream, in the order
    # nodes actually fire -- this matches what route_taken accumulates in state.
    execution_path = ["START"]

    # We collect each agent's final output text here for the summary step later
    agent_outputs = {"market_analyst": "", "financial_profiler": "", "competitive_mapper": ""}

    # Fresh initial state for this run -- per the spec, we do NOT reuse session_state for the graph
    initial_state = {
        "company_name": company_name.strip(),
        "messages": [],
        "market_analysis": "",
        "financial_profile": "",
        "competitive_map": "",
        "current_agent": "",
        "agent_reasoning": {},
        "iteration": 0,
        "route_taken": [],
    }

    # stream_mode="updates" yields one dict per finished node: {node_name: {state updates...}}
    # This is what makes the UI "live" -- we react the instant each node completes.
    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in update.items():

            if node_name == "supervisor":
                execution_path.append("supervisor")

                # The supervisor just decided what runs next -- mark that agent "active"
                # so the user sees it light up before it actually starts working.
                decision = node_output.get("agent_reasoning", {}).get("routing_decision")
                if decision in statuses:
                    statuses[decision] = "active"
                    status_panel_placeholder.markdown(render_status_panel(statuses), unsafe_allow_html=True)

            else:
                # An agent node just finished -- mark it done, store its output,
                # and immediately render its expander in the right column.
                execution_path.append(node_name)
                statuses[node_name] = "done"
                status_panel_placeholder.markdown(render_status_panel(statuses), unsafe_allow_html=True)

                output_text = node_output.get(OUTPUT_STATE_KEY[node_name], "")
                agent_outputs[node_name] = output_text

                with output_placeholders[node_name].container():
                    with st.expander(AGENT_INFO[node_name]["label"], expanded=True):
                        st.markdown(output_text)

    execution_path.append("END")

    # -----------------------------------------------------------------------
    # Final summary -- one extra LLM call outside the graph
    # -----------------------------------------------------------------------
    st.header("Synthesized summary")

    summary_llm = ChatCerebras(
        model="gpt-oss-120b",
        api_key=os.environ["Cerebras_API_KEY"],
        temperature=0.3,
    )
    summary_system_prompt = (
        "You are a senior analyst. Read the three reports below -- market analysis, "
        "financial profile, and competitive map -- and write ONE synthesized paragraph "
        "that pulls them together into a coherent picture of the company's position. "
        "Do not just restate each report; connect them."
    )
    summary_user_prompt = (
        f"Company: {company_name.strip()}\n\n"
        f"Market analysis:\n{agent_outputs['market_analyst']}\n\n"
        f"Financial profile:\n{agent_outputs['financial_profiler'] or '(skipped by the supervisor)'}\n\n"
        f"Competitive map:\n{agent_outputs['competitive_mapper']}"
    )
    summary_response = summary_llm.invoke(
        [SystemMessage(content=summary_system_prompt), HumanMessage(content=summary_user_prompt)]
    )
    st.markdown(summary_response.content)

    # -----------------------------------------------------------------------
    # Graph execution path -- shown at the very bottom
    # -----------------------------------------------------------------------
    st.header("Graph execution path")

    # Wrap into rows of at most 6 steps so long paths stay readable
    ROW_SIZE = 6
    for row_start in range(0, len(execution_path), ROW_SIZE):
        row_steps = execution_path[row_start:row_start + ROW_SIZE]
        row_columns = st.columns(len(row_steps))
        for column, step_name in zip(row_columns, row_steps):
            with column:
                st.markdown(render_path_step(step_name), unsafe_allow_html=True)

    # Plain copyable text version of the same path
    path_text = " → ".join(execution_path)
    st.code(path_text, language=None)

elif run_clicked:
    st.warning("Please enter a company name first.")
