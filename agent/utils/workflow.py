# agent/workflow.py
from langgraph.graph import StateGraph, END, START
from agent.utils.nodes import supervisor_router, route_supervisor, physician_review, report_agent, verify_end_of_work
from agent.utils.state import AgentState


def build_workflow(diagnostic_agent):
    workflow = StateGraph(AgentState)

    # =====================================================
    # NODES
    # =====================================================

    workflow.add_node(
        "supervisor",
        supervisor_router
    )

    workflow.add_node(
        "physician_review",
        physician_review
    )

    workflow.add_node(
        "report_agent",
        report_agent
    )

    workflow.add_node(
        "diagnostic_agent",
        diagnostic_agent
    )

    # =====================================================
    # START
    # =====================================================

    workflow.add_edge(
        START,
        "supervisor"
    )

    # =====================================================
    # SUPERVISOR ROUTING
    # =====================================================

    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "diagnostic_agent":
                "diagnostic_agent",

            "physician_review":
                "physician_review",

            "report_agent":
                "report_agent",

            "END":
                END
        }
    )
    # =====================================================
    # PHYSICIAN REVIEW
    # =====================================================
    workflow.add_conditional_edges(
        "diagnostic_agent",
        verify_end_of_work,
        {
            "physician_review":
                "physician_review",
            "END":
            END


        }
    )
    workflow.add_edge(
        "physician_review",
        "supervisor"
    )

    # =====================================================
    # REPORT AGENT
    # =====================================================

    workflow.add_edge(
        "report_agent",
        END
    )

    return workflow

