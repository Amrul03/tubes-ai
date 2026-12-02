"""Graf LangGraph SehatRantau (Guide §5, §8.2)."""
from langgraph.graph import END, START, StateGraph

from sehatrantau.agents import classifier, health_info, intake, medication, nodes, reviewer, triage
from sehatrantau.settings import MAX_FOLLOWUP, MAX_REVISION
from sehatrantau.state import SehatState


def after_intake(s):
    return "ask_user" if s.get("missing_info") and s.get("followup_count", 0) < MAX_FOLLOWUP else "triage"


def after_triage(s):
    return "emergency_response" if s.get("is_emergency") else "classifier"


def after_info(s):
    return "medication" if s.get("allow_selfcare") else "reviewer"


def after_review(s):
    if not s.get("review_passed") and s.get("revision_count", 0) < MAX_REVISION:
        return "health_info"
    return "report_writer"


def build_graph(checkpointer=None):
    b = StateGraph(SehatState)
    b.add_node("intake", intake.run)
    b.add_node("ask_user", nodes.ask_user)
    b.add_node("triage", triage.run)
    b.add_node("emergency_response", nodes.emergency_response)
    b.add_node("classifier", classifier.run)
    b.add_node("health_info", health_info.run)
    b.add_node("medication", medication.run)
    b.add_node("reviewer", reviewer.run)
    b.add_node("report_writer", nodes.report_writer)

    b.add_edge(START, "intake")
    b.add_conditional_edges("intake", after_intake, ["ask_user", "triage"])
    b.add_edge("ask_user", "intake")
    b.add_conditional_edges("triage", after_triage, ["emergency_response", "classifier"])
    b.add_edge("emergency_response", END)
    b.add_edge("classifier", "health_info")
    b.add_conditional_edges("health_info", after_info, ["medication", "reviewer"])
    b.add_edge("medication", "reviewer")
    b.add_conditional_edges("reviewer", after_review, ["health_info", "report_writer"])
    b.add_edge("report_writer", END)
    return b.compile(checkpointer=checkpointer)


# Untuk LangGraph Studio: server Studio menyediakan penyimpanan state sendiri,
# jadi graf diekspor TANPA checkpointer.
graph = build_graph()
