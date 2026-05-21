from langgraph.graph import END
from agent.utils.state import AgentState
from agent.utils.models.llm import model
from agent.utils.tools.search import search_tool
from agent.utils.tools.rag import finance_knowledge_base
from agent.utils.prompts import report_agent_prompt
from langgraph.prebuilt import ToolNode
from typing import Literal
from pydantic import BaseModel


# 1. Define the Tools and the ToolNode
tools = [search_tool, finance_knowledge_base]
tool_node = ToolNode(tools)

# 2. Bind the tools to the model
# This tells the LLM "You have these specific functions available"
model_with_tools = model.bind_tools(tools)


class RouterDecision(BaseModel):
    """
    Supervisor routing decision.
    """

    next_agent: Literal[
        "diagnostic_agent",
        "physician_review",
        "report_agent",
        "END"
    ]


router_model = model.with_structured_output(
    RouterDecision
)


# =========================================================
# SUPERVISOR
# =========================================================
def supervisor_router(state: AgentState):

    messages = state["messages"]

    decision = router_model.invoke(
        f"""
        You are the supervisor of a medical
        multi-agent diagnostic system.

        Your role is to orchestrate the workflow.
        
        Available routes:

        1. diagnostic_agent
           - initial patient interaction
           - symptom collection
           - asking medical intake questions
           -user answers the questions
           - interim care recommendations

        2. physician_review
           - human-in-the-loop validation
           - physician approval/review
           - escalation to doctor

        3. report_agent
           - generate final structured report
           - summarize findings
           - provide diagnostic summary

        4. END
           - workflow completed

        Workflow Order:
        supervisor
        -> diagnostic_agent
        -> physician_review
        -> report_agent
        -> END

        Conversation:
        {messages}
        """
    )

    return {
        "next_agent": decision.next_agent
    }


def route_supervisor(state: AgentState):
    return state["next_agent"]


def physician_review(state: AgentState):
    """
    Human-in-the-loop physician review.
    Replace this later with:
    interrupt()
    or human approval workflow.
    """

    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Physician review completed. "
                    "Case validated by medical reviewer."
                )
            }
        ]
    }


# =========================================================
# REPORT AGENT
# =========================================================

def report_agent(state: AgentState):
    """
    Generates the final medical report.
    """

    agent_chain = report_agent_prompt | model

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


# =========================================================
# REPORT ROUTING
# =========================================================
#
# def report_should_continue(state: AgentState):
#
#     return "supervisor"
#


