from app.models import GraphState
from app.llm import extract_requirements_with_claude
from langgraph.types import interrupt
from app.llm import generate_response_outline
from app.llm import analyze_risks_with_claude
from app.llm import score_requirements_with_claude
from app.llm import detect_competitive_signals_with_claude


def requirement_extraction_node(state: GraphState):

    print("Running requirement extraction...")

    try:
        requirements = extract_requirements_with_claude(
        state["rfp_text"]
        )
    except Exception as e:
        print(f"Requirement extraction failed: {e}")
        requirements = []

    state["requirements"] = requirements

    return state


def risk_analysis_node(state: GraphState):

    print("Running Claude risk analysis...")

    try:
        risks = analyze_risks_with_claude(
        rfp_text=state["rfp_text"],
        requirements=state["requirements"]
        )
    except Exception as e:
        print(f"Requirement extraction failed: {e}")
        risks = []

    state["risks"] = risks

    return state


def human_review_node(state: GraphState):

    print("Interrupting for human review...")

    review_data = {
        "requirements": state["requirements"],
        "risks": state["risks"]
    }

    decision = interrupt(review_data)

    state["human_review_status"] = decision["action"]
    state["review_notes"] = decision["notes"]

    return state


def outline_generation_node(state: GraphState):

    print("Generating response outline...")

    try:
        outline = generate_response_outline(
        state["requirements"],
        state["risks"]
        )
    except Exception as e:
        print(f"Requirement extraction failed: {e}")
        outline = []

    state["response_outline"] = outline

    return state


def route_after_requirements(state: GraphState):

    requirements = state["requirements"]

    risk_keywords = [
        "compliance",
        "security",
        "soc 2",
        "iso",
        "pii",
        "encryption",
        "audit",
        "data residency",
        "sla",
        "ip ownership"
    ]

    for req in requirements:
        category = req["category"].lower()
        description = req["description"].lower()

        if category in ["compliance", "security", "legal"]:
            return "risk_analysis"

        if any(keyword in description for keyword in risk_keywords):
            return "risk_analysis"

    return "competitive_signals"

def fit_scoring_node(state: GraphState):

    print("Running fit scoring...")
    
    try:
        fit_scores = score_requirements_with_claude(
            state["requirements"]
        )
    except Exception as e:
        print(f"Requirement extraction failed: {e}")
        fit_scores = []

    state["fit_scores"] = fit_scores

    return state


def competitive_signal_node(state: GraphState):

    print("Detecting competitive signals...")

    signals = detect_competitive_signals_with_claude(
        rfp_text=state["rfp_text"],
        requirements=state["requirements"]
    )

    state["competitive_signals"] = signals

    return state