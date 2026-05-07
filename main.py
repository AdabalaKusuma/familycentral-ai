"""
main.py  –  FastAPI REST API  (LangGraph-based, multi-collection + user-scoped).

Ingestion endpoints invoke the LangGraph INGEST graph.
Query endpoints invoke the LangGraph QUERY graph.
Both expose a /stream variant that returns Server-Sent Events so callers can
watch each node execute in real time.
"""

import json
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_pipeline import (
    # graph runners
    extract_and_store_document,
    store_texts,
    store_json,
    search_and_answer,
    search_only,
    stream_ingest,
    stream_query,
    # stats / admin
    get_user_doc_count,
    get_all_doc_counts,
    clear_user_data,
    clear_all_collections,
    # constants
    COLLECTIONS,
    IngestState,
    QueryState,
)

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG API — LangGraph + Multi-Collection + User Scoped",
    description=(
        "Document ingestion and retrieval powered by LangGraph state machines.\n\n"
        "**Ingest graph nodes**: classify_document → [extract_content] → "
        "resolve_category → mask_and_flatten → embed_and_store\n\n"
        "**Query graph nodes**: embed_query → retrieve_context → generate_answer"
    ),
    version="5.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    texts:    list[str]
    user_id:  str
    category: Optional[str] = "general"   # health | invoice | insurance | general


class JsonRequest(BaseModel):
    data:     dict | list
    user_id:  str
    category: Optional[str] = "general"


class SearchRequest(BaseModel):
    query:    str
    user_id:  str
    top_k:    Optional[int] = 5
    category: Optional[str] = None        # None = search all collections


class AskRequest(BaseModel):
    query:    str
    user_id:  str
    top_k:    Optional[int] = 5
    category: Optional[str] = None


# ── Root / health ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status":      "running",
        "engine":      "LangGraph",
        "collections": list(COLLECTIONS.keys()),
        "ingest_graph": [
            "classify_document",
            "extract_content (files only)",
            "resolve_category",
            "mask_and_flatten",
            "embed_and_store",
        ],
        "query_graph": [
            "embed_query",
            "retrieve_context",
            "generate_answer",
        ],
        "note": "All endpoints require user_id",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "doc_counts": get_all_doc_counts()}


@app.get("/user/{user_id}/stats")
def user_stats(user_id: str):
    return {
        "user_id":    user_id,
        "doc_counts": get_user_doc_count(user_id),
    }


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_file(
    file:     UploadFile = File(...),
    user_id:  str = "default_user",
    doc_type: str = "auto",
):
    """
    Upload a PDF or image → run the LangGraph ingest graph.

    The graph:
    1. classify_document  – decides collection (or defers for 'auto')
    2. extract_content    – Azure Document Intelligence OCR / field extraction
    3. resolve_category   – finalises collection after seeing extracted text
    4. mask_and_flatten   – PII masking + JSON flattening
    5. embed_and_store    – BGE embed → Qdrant upsert
    """
    ALLOWED = {
        "application/pdf",
        "image/jpeg", "image/jpg",
        "image/png", "image/tiff", "image/bmp",
    }
    if file.content_type not in ALLOWED:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type '{file.content_type}'.",
        )

    file_bytes = await file.read()

    final_state = extract_and_store_document(
        file_bytes=file_bytes,
        user_id=user_id,
        filename=file.filename,
        doc_type=doc_type,
    )

    if final_state.get("error"):
        raise HTTPException(status_code=500, detail=final_state["error"])

    if not final_state.get("extracted"):
        raise HTTPException(status_code=422, detail="No content extracted from file.")

    return {
        "status":         "success",
        "engine":         "LangGraph",
        "nodes_executed": final_state.get("node_trace", []),
        "user_id":        user_id,
        "filename":       file.filename,
        "detected_type":  final_state.get("category_resolved"),
        "collection":     final_state.get("collection"),
        "extracted_json": final_state.get("extracted"),
        "stored_points":  final_state.get("stored_count", 0),
    }


@app.post("/upload/stream")
async def upload_file_stream(
    file:     UploadFile = File(...),
    user_id:  str = "default_user",
    doc_type: str = "auto",
):
    """
    Same as /upload but returns Server-Sent Events so the caller can watch
    each LangGraph node execute in real time.

    SSE event format:
      data: {"node": "extract_content", "stored_count": 0, "error": null}
    """
    ALLOWED = {
        "application/pdf",
        "image/jpeg", "image/jpg",
        "image/png", "image/tiff", "image/bmp",
    }
    if file.content_type not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Unsupported type '{file.content_type}'.")

    file_bytes = await file.read()

    initial: IngestState = {
        "file_bytes":        file_bytes,
        "doc_type":          doc_type,
        "user_id":           user_id,
        "filename":          file.filename,
        "raw_texts":         None,
        "raw_json":          None,
        "category":          None,
        "extracted":         None,
        "category_resolved": None,
        "collection":        None,
        "flat_text":         None,
        "masked_text":       None,
        "stored_count":      0,
        "error":             None,
        "node_trace":        [],
    }

    def event_generator():
        for node_name, snapshot in stream_ingest(initial):
            payload = json.dumps({
                "node":              node_name,
                "category_resolved": snapshot.get("category_resolved"),
                "collection":        snapshot.get("collection"),
                "stored_count":      snapshot.get("stored_count", 0),
                "error":             snapshot.get("error"),
            })
            yield f"data: {payload}\n\n"
        yield "data: {\"node\": \"__end__\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Store ──────────────────────────────────────────────────────────────────────

@app.post("/store/text")
def store_text_route(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="texts cannot be empty.")

    final_state = store_texts(
        texts=request.texts,
        user_id=request.user_id,
        category=request.category,
    )
    return {
        "status":         "success",
        "engine":         "LangGraph",
        "nodes_executed": final_state.get("node_trace", []),
        "user_id":        request.user_id,
        "collection":     final_state.get("collection"),
        "stored":         final_state.get("stored_count", 0),
    }


@app.post("/store/json")
def store_json_route(request: JsonRequest):
    final_state = store_json(
        data=request.data,
        user_id=request.user_id,
        category=request.category,
    )
    return {
        "status":         "success",
        "engine":         "LangGraph",
        "nodes_executed": final_state.get("node_trace", []),
        "user_id":        request.user_id,
        "collection":     final_state.get("collection"),
        "stored":         final_state.get("stored_count", 0),
    }


# ── Search & Ask ───────────────────────────────────────────────────────────────

@app.post("/search")
def search_route(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    # search_only runs embed_query + retrieve_context (no LLM call)
    results = search_only(
        query=request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        category=request.category,
    )
    return {
        "engine":   "LangGraph",
        "user_id":  request.user_id,
        "query":    request.query,
        "category": request.category or "all",
        "results":  results,
    }


@app.post("/ask")
def ask_route(request: AskRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    final_state = search_and_answer(
        query=request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        category=request.category,
    )

    if not final_state.get("context"):
        raise HTTPException(status_code=404, detail="No documents found for this user.")

    return {
        "engine":         "LangGraph",
        "nodes_executed": final_state.get("node_trace", []),
        "user_id":        request.user_id,
        "query":          request.query,
        "category":       request.category or "all",
        "answer":         final_state.get("answer"),
        "context":        final_state.get("context", []),
    }


@app.post("/ask/stream")
async def ask_stream_route(request: AskRequest):
    """
    Same as /ask but streams each query graph node via SSE.

    SSE event format:
      data: {"node": "retrieve_context", "context_count": 3, "answer": null}
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    initial: QueryState = {
        "query":      request.query,
        "user_id":    request.user_id,
        "top_k":      request.top_k or 5,
        "category":   request.category,
        "embedding":  None,
        "context":    [],
        "answer":     None,
        "error":      None,
        "node_trace": [],
    }

    def event_generator():
        for node_name, snapshot in stream_query(initial):
            payload = json.dumps({
                "node":          node_name,
                "context_count": len(snapshot.get("context") or []),
                "answer":        snapshot.get("answer"),
                "error":         snapshot.get("error"),
            })
            yield f"data: {payload}\n\n"
        yield "data: {\"node\": \"__end__\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Clear ──────────────────────────────────────────────────────────────────────

@app.delete("/user/{user_id}/clear")
def clear_user_route(user_id: str):
    result = clear_user_data(user_id)
    return {"status": "success", "user_id": user_id, "cleared": result}


@app.delete("/admin/clear-all")
def clear_all_route():
    clear_all_collections()
    return {"status": "success", "message": "All collections cleared."}