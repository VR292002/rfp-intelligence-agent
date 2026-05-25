from fastapi import FastAPI, UploadFile, File
import uuid
import shutil
import os
from app.ingest import extract_text_from_pdf
from app.retrieval import store_document_chunks, search_rfp
from app.llm import generate_rag_answer
from app.graph import graph, graph_config_store
from pydantic import BaseModel
from langgraph.types import Command
from app.store import DOCUMENT_STORE,analysis_store
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

upload_dir = "uploads"
os.makedirs(upload_dir, exist_ok=True)

class AskRequest(BaseModel):
    thread_id: str
    question: str

@app.get("/")
async def root():
    return {"message": "RFP Agent is running"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    thread_id = str(uuid.uuid4())

    file_path = os.path.join(upload_dir, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    extracted_text = extract_text_from_pdf(file_path)

    DOCUMENT_STORE[thread_id] = {
    "filename": file.filename,
    "text": extracted_text
}

    chunk_count = store_document_chunks(
        thread_id=thread_id,
        text=extracted_text,
        filename=file.filename
    )

    return {
        "thread_id": thread_id,
        "filename": file.filename,
        "chunks_stored": chunk_count,
        "text_preview": extracted_text[:500]
    }


@app.post("/ask")
async def ask_question(request: AskRequest):
    matches = search_rfp(
        thread_id=request.thread_id,
        question=request.question
    )

    answer = generate_rag_answer(
        question=request.question,
        context_chunks=matches
    )

    return {
        "thread_id": request.thread_id,
        "question": request.question,
        "answer": answer,
        "source": matches
    }

@app.post("/analyse/{thread_id}")
async def analyse_rfp(thread_id: str):

    document = DOCUMENT_STORE.get(thread_id)

    if document is None:
        return {
            "error": "No document found for this thread_id. Please upload the RFP again."
        }

    combined_text = document["text"]

    initial_state = {
        "thread_id": thread_id,
        "rfp_text": combined_text,

        "requirements": [],
        "risks": [],

        "fit_scores": [],
        "competitive_signals": [],

        "human_review_status": None,
        "review_notes": None,
        "response_outline": None
    }

    config = {
    "configurable": {
        "thread_id": thread_id
    }
    }

    graph_config_store[thread_id] = config

    result = graph.invoke(
    initial_state,
    config=config
    )

    return result

@app.get("/review/{thread_id}")
async def get_review(thread_id: str):

    config = graph_config_store[thread_id]

    state = graph.get_state(config)

    return {
        "thread_id": thread_id,
        "next_node": state.next,
        "state_values": state.values
    }

class ReviewDecision(BaseModel):
    action: str
    notes: str = ""


@app.post("/review/{thread_id}/decision")
async def submit_review_decision(
    thread_id: str,
    decision: ReviewDecision
):

    config = graph_config_store[thread_id]

    result = graph.invoke(
        Command(
            resume={
                "action": decision.action,
                "notes": decision.notes
            }
        ),
        config=config
    )

    analysis_store[thread_id] = result

    return {
        "message": "Graph resumed",
        "result": result
    }

@app.get("/intelligence/{thread_id}")
async def get_intelligence(thread_id: str):

    result = analysis_store.get(thread_id)

    if result is None:
        return {"error": "No completed analysis found for this thread_id"}

    fit_scores = result.get("fit_scores", [])

    if fit_scores:
        status_weights = {
            "Met": 1.0,
            "Partial": 0.5,
            "Gap": 0.0
        }

        overall_score = sum(
            status_weights.get(score.get("status", "Gap"), 0.0)
            for score in fit_scores
        ) / len(fit_scores)
    else:
        overall_score = 0.0

    return {
        "thread_id": result.get("thread_id"),
        "rfp_file": result.get("rfp_file", "Uploaded RFP"),
        "requirements": result.get("requirements", []),
        "fit_score_card": {
            "overall_score": overall_score,
            "scores": fit_scores,
            "gap_summary": f"{len([s for s in fit_scores if s.get('status') == 'Gap'])} gaps identified"
        },
        "risks": result.get("risks", []),
        "competitive_signals": result.get("competitive_signals", []),
        "human_review": {
            "status": "Completed" if result.get("human_review_status") else "Pending",
            "action": result.get("human_review_status"),
            "notes": result.get("review_notes")
        },
        "response_outline": result.get("response_outline")
    }