from typing import TypedDict, List, Optional


class Requirement(TypedDict):
    id: str
    category: str
    description: str
    priority: str
    source_ref: str


class Risk(TypedDict):
    type: str
    severity: str
    description: str
    source_ref: str

class FitScore(TypedDict):
    req_id: str
    status: str
    confidence: float
    justification: str
    source_ref: str


class GraphState(TypedDict):
    thread_id: str
    rfp_text: str

    requirements: List[Requirement]
    risks: List[Risk]

    fit_scores: Optional[List[FitScore]]
    competitive_signals: Optional[list]

    human_review_status: Optional[str]
    review_notes: Optional[str]
    response_outline: Optional[str]