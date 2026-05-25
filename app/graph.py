from langgraph.graph import StateGraph, END
from app.models import GraphState
from app.agents import human_review_node
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from app.agents import ( route_after_requirements, fit_scoring_node, outline_generation_node, requirement_extraction_node,risk_analysis_node)
from app.agents import competitive_signal_node

workflow = StateGraph(GraphState)

workflow.add_node(
    "requirement_extraction",
    requirement_extraction_node
)

workflow.add_node(
    "risk_analysis",
    risk_analysis_node
)

workflow.add_node(
    "human_review",
    human_review_node
)

workflow.add_node(
    "outline_generation",
    outline_generation_node
)

workflow.add_node(
    "fit_scoring",
    fit_scoring_node
)

workflow.add_node(
    "competitive_signals",
    competitive_signal_node
)
workflow.set_entry_point("requirement_extraction")

workflow.add_edge(
    "requirement_extraction",
    "fit_scoring"
)

workflow.add_conditional_edges(
    "fit_scoring",
    route_after_requirements
)

workflow.add_edge(
    "risk_analysis",
    "competitive_signals"
)

workflow.add_edge(
    "competitive_signals",
    "human_review"
)

workflow.add_edge(
    "human_review",
    "outline_generation"
)

workflow.add_edge(
    "outline_generation",
    END
)

memory = InMemorySaver()

graph = workflow.compile(
    checkpointer=memory
)
graph_config_store = {}