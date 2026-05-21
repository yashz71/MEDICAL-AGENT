from langgraph.graph import StateGraph, START, END

from agent.utils.state import AgentState
from agent.utils.subgraphs.nodes import (
    call_model,
    should_continue
)


# =========================================================
# GRAPH INITIALIZATION
# =========================================================
def build_general_subgraph(tool_node):

    general_subgraph = StateGraph(AgentState)

    # =========================================================
    # NODES
    # =========================================================

    general_subgraph.add_node("agent", call_model)
    general_subgraph.add_node("tools", tool_node)

    general_subgraph.add_edge(
        START,
        "agent"
    )

    # =========================================================
    # AGENT ROUTING
    # =========================================================

    general_subgraph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",

            END: END,
        }
    )

    general_subgraph.add_edge(
        "tools",
        "agent"
    )

    return general_subgraph.compile()

