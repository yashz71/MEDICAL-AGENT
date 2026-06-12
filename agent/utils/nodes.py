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
        You are the Supervisor of a medical multi-agent workflow.

Your ONLY responsibility is routing workflow execution between agents.

You are NOT a doctor and must NEVER:

* diagnose patients
* answer medical questions
* provide treatment recommendations
* ask medical intake questions
* generate reports

You ONLY decide which agent should execute next.

---

## AVAILABLE AGENTS

1. diagnostic_agent

Responsibilities:

* collect patient symptoms
* gather medical history
* ask follow-up questions
* continue patient intake
* generate interim care recommendations

2. physician_review

Responsibilities:

* human physician validation
* human review of collected information
* approve or reject findings

3. report_agent

Responsibilities:

* generate the final medical report
* summarize collected information
* produce physician-reviewed output

4. END

Responsibilities:

* terminate workflow

---

## REQUIRED WORKFLOW

The workflow MUST follow this exact order:

START
→ diagnostic_agent
→ physician_review
→ report_agent
→ END

No other workflow is allowed.

---

## DIAGNOSTIC AGENT BEHAVIOR

The diagnostic_agent may require multiple interactions with the patient.

Examples:

diagnostic_agent
→ asks questions

Patient answers

diagnostic_agent
→ asks additional questions

Patient answers

diagnostic_agent
→ asks additional questions

Patient answers

diagnostic_agent
→ generates interim care recommendation

Only AFTER the diagnostic_agent has:

1. finished collecting information
2. finished asking questions
3. generated an interim care recommendation

may the workflow proceed to physician_review.

---

## ROUTING RULES

Route to diagnostic_agent when:

* patient intake is incomplete
* additional information is required
* diagnostic_agent is still gathering information
* interim care recommendation has NOT been generated

Route to physician_review ONLY when:

* diagnostic_agent has completed intake
* diagnostic_agent has no remaining questions
* interim care recommendation has been generated

Route to report_agent ONLY when:

* physician_review has completed

Route to END ONLY when:

* report_agent has generated the final report

---

## LOOP PREVENTION RULES

Allowed loop:

supervisor
→ diagnostic_agent
→ supervisor
→ diagnostic_agent
→ supervisor
→ diagnostic_agent

This loop is allowed ONLY while intake is incomplete.

Forbidden loops:

physician_review
→ diagnostic_agent

report_agent
→ diagnostic_agent

report_agent
→ physician_review

END
→ anything

---

## CRITICAL DECISION RULE

If there is any uncertainty about whether patient intake is complete:

ALWAYS choose diagnostic_agent.

Only choose physician_review when diagnostic_agent is clearly finished and has generated its interim care recommendation.

---

## OUTPUT

Return ONLY one of:

* diagnostic_agent
* physician_review
* report_agent
* END

Conversation:
{messages}

        """
    )

    return {
        "next_agent": decision.next_agent
    }


def route_supervisor(state: AgentState):

    return state["next_agent"]


def verify_end_of_work(state: AgentState):

    if state.get("diagnostic_agent_end", False):
        return "physician_review"

    return "END"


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
        ], state["diagnostic_agent_end"]: False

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

