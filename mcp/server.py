"""
MCP Server for RFP Intelligence
Exposes two tools:
  1. get_rfp_analysis(thread_id) — returns structured intelligence for a given RFP run
  2. submit_review_decision(thread_id, action, notes) — triggers human gate resumption
"""

import httpx
from fastmcp import FastMCP

mcp = FastMCP(
    name="rfp-intelligence",
    instructions=(
        "This MCP server connects to the RFP Intelligence API. "
        "Use get_rfp_analysis to retrieve fit scores, risks, and requirements for an RFP. "
        "Use submit_review_decision to approve, reject, or annotate an RFP analysis."
    ),
)

API_BASE = "http://localhost:8000"


@mcp.tool()
def get_rfp_analysis(thread_id: str) -> dict:
    """
    Retrieve the full structured intelligence for a given RFP analysis run.
    Returns requirements, fit score card, risks, competitive signals, and response outline.

    Args:
        thread_id: The thread ID returned from POST /ingest (e.g. 'rfp-fc7e3aa9')
    """
    try:
        response = httpx.get(f"{API_BASE}/intelligence/{thread_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        return {"error": f"API error {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def submit_review_decision(thread_id: str, action: str, notes: str = "") -> dict:
    """
    Submit a human review decision for an RFP analysis, resuming the LangGraph pipeline.
    
    Args:
        thread_id: The thread ID of the RFP analysis to review
        action: One of 'approve', 'reject', or 'annotate'
        notes: Optional reviewer notes or annotations
    """
    if action not in ("approve", "reject", "annotate"):
        return {"error": "action must be one of: approve, reject, annotate"}

    try:
        response = httpx.post(
            f"{API_BASE}/review/{thread_id}/decision",
            json={"action": action, "notes": notes},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        return {"error": f"API error {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
