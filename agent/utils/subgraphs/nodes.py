from langgraph.graph import END
from langchain_core.messages import AIMessage

from agent.utils.state import AgentState
from agent.utils.subgraphs.prompts import agent_prompt
import agent.startup.mcp as mcp
from langchain_core.messages import ToolMessage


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
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            if msg.name == "recommend_interim_care":
                return {
                    "messages": [response],
                    "diagnostic_agent_end": True
                }
            break

    return {
        "messages": [response]


    }


def should_continue(state: AgentState):

    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        if last_message.tool_calls[0]["name"] == "recommend_interim_care":
            state["diagnostic_agent_end"] = True
            print(f"state : {state['diagnostic_agent_end']}")
        return "tools"

    print(f"state : {state.get('diagnostic_agent_end', False)}")

    return END

