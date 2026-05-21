from typing import TypedDict, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.graph import END
from langchain_core.messages import AIMessage

from agent.utils.state import AgentState
from agent.utils.subgraphs.prompts import agent_prompt
import agent.startup.mcp as mcp



# =========================================================
# LLM NODE
# =========================================================
def call_model(state: AgentState):

    print("--- MEDICAL MCP AGENT ACTIVE ---")

    agent_chain = agent_prompt | mcp.hist_model_with_tools

    response = agent_chain.invoke({
        "messages": state["messages"],
        "summary": state.get(
            "summary",
            "No previous summary available."
        )
    })

    return {
        "messages": [response]

    }


def should_continue(state: AgentState):

    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return END

