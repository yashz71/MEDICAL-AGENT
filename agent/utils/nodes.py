from langgraph.graph import END
from langgraph.types import interrupt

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
        multi-agent diagnostic workflow.
        
        Your responsibility is ONLY to orchestrate
        the workflow between agents.
        
        You must NEVER:
        - answer medical questions yourself
        - diagnose patients
        - restart completed workflow stages
        - loop endlessly between agents
        
        --------------------------------------------------
        AVAILABLE ROUTES
        --------------------------------------------------
        
        1. diagnostic_agent
           Responsibilities:
           - collect patient symptoms
           - ask intake questions
           - gather medical history
           - provide interim care recommendations
        
        2. physician_review
           Responsibilities:
           - human-in-the-loop medical validation
           - physician escalation/review
        
        3. report_agent
           Responsibilities:
           - generate final structured report
           - summarize patient findings
           - generate escalation summary
        
        4. END
           Responsibilities:
           - terminate workflow after report generation
        
        --------------------------------------------------
        WORKFLOW ORDER
        --------------------------------------------------
        
        START
        -> diagnostic_agent
        -> physician_review
        -> report_agent
        -> END
        
        --------------------------------------------------
        STRICT ROUTING RULES
        --------------------------------------------------
        
        1. Route to diagnostic_agent ONLY if:
           - patient intake is incomplete
           - questions are still being asked
           - interim care has not yet been generated
        
        2. Route to physician_review ONLY if:
           - diagnostic_agent completed questioning
           - interim care recommendation was generated
        
        3. Route to report_agent ONLY if:
           - physician review is completed
        
        4. Route to END ONLY if:
           - final report has been generated
        
        --------------------------------------------------
        CRITICAL RULES
        --------------------------------------------------
        
        - Never route back to diagnostic_agent
          after physician_review has completed.
        
        - Never restart questioning after
          report generation.
        
        - Never create loops between agents.
        
        - The workflow must terminate after:
          report_agent -> END
        
        --------------------------------------------------
        EXAMPLE
        --------------------------------------------------
        
        Correct Flow:
        
        supervisor
        -> diagnostic_agent
        
        diagnostic_agent
        -> asks patient questions
        -> receives user answers
        -> generates interim care recommendation
        
        supervisor
        -> physician_review
        
        physician_review completed
        
        supervisor
        -> report_agent
        
        report_agent generates final report
        
        supervisor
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
    review = interrupt(
        {
            "type": "physician_review",
            "message":
                "Physician review required.",
            "patient_data": state["messages"]
        }
    )

    return {
        "messages": [
            {
                "role": "system",
                "content":
                    f"Physician review completed: {review}"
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

