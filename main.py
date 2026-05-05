"""
main.py  –  FastAPI REST API (multi-collection + user-scoped).
"""

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from rag_pipeline import (
    extract_document,
    store_document,
    store_texts,
    store_json,
    search_qdrant,
    generate_answer,
    get_user_doc_count,
    get_all_doc_counts,
    clear_user_data,
    clear_all_collections,
    COLLECTIONS,
)

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG API — Multi-Collection + User Scoped",
    description=(
        "Upload docs → auto-routed to health/invoice/insurance/general collection\n"
        "All data is scoped per user_id"
    ),
    version="4.0.0",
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
    category: Optional[str] = None   # None = search all collections

class AskRequest(BaseModel):
    query:    str
    user_id:  str
    top_k:    Optional[int] = 5
    category: Optional[str] = None


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status":      "running",
        "collections": list(COLLECTIONS.keys()),
        "note":        "All endpoints require user_id",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "doc_counts": get_all_doc_counts()}


@app.get("/user/{user_id}/stats")
def user_stats(user_id: str):
    """Get document counts per collection for a specific user."""
    return {
        "user_id":   user_id,
        "doc_counts": get_user_doc_count(user_id),
    }


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_file(
    file:     UploadFile = File(...),
    user_id:  str = "default_user",
    doc_type: str = "auto",           # auto | health | invoice | insurance | id
):
    """
    Upload a PDF or image.
    - doc_type='auto'      → auto-classify by content keywords
    - doc_type='health'    → force to health collection
    - doc_type='invoice'   → force to invoice collection
    - doc_type='insurance' → force to insurance collection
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

    try:
        extracted = extract_document(file_bytes, doc_type)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Azure extraction failed: {exc}")

    if not extracted:
        raise HTTPException(status_code=422, detail="No content extracted from file.")

    collection, category, count, flat_text = store_document(
        extracted,
        user_id=user_id,
        filename=file.filename,
        doc_type=doc_type,
    )

    return {
        "status":         "success",
        "user_id":        user_id,
        "filename":       file.filename,
        "detected_type":  category,
        "collection":     collection,
        "extracted_json": extracted,
        "stored_points":  count,
    }


# ── Store ──────────────────────────────────────────────────────────────────────

@app.post("/store/text")
def store_text_route(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="texts cannot be empty.")
    count = store_texts(request.texts, user_id=request.user_id, category=request.category)
    return {
        "status":     "success",
        "user_id":    request.user_id,
        "collection": COLLECTIONS.get(request.category, "rag_general"),
        "stored":     count,
    }


@app.post("/store/json")
def store_json_route(request: JsonRequest):
    count, flat_texts = store_json(
        request.data,
        user_id=request.user_id,
        category=request.category,
    )
    return {
        "status":          "success",
        "user_id":         request.user_id,
        "collection":      COLLECTIONS.get(request.category, "rag_general"),
        "stored":          count,
        "flattened_texts": flat_texts,
    }


# ── Search & Ask ───────────────────────────────────────────────────────────────

@app.post("/search")
def search_route(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")
    results = search_qdrant(
        request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        category=request.category,
    )
    return {
        "user_id":  request.user_id,
        "query":    request.query,
        "category": request.category or "all",
        "results":  results,
    }


@app.post("/ask")
def ask_route(request: AskRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty.")

    context = search_qdrant(
        request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        category=request.category,
    )
    if not context:
        raise HTTPException(status_code=404, detail="No documents found for this user.")

    answer = generate_answer(request.query, context)
    return {
        "user_id":  request.user_id,
        "query":    request.query,
        "category": request.category or "all",
        "answer":   answer,
        "context":  context,
    }


# ── Clear ──────────────────────────────────────────────────────────────────────

@app.delete("/user/{user_id}/clear")
def clear_user_route(user_id: str):
    """Delete all documents for a specific user (across all collections)."""
    result = clear_user_data(user_id)
    return {"status": "success", "user_id": user_id, "cleared": result}


@app.delete("/admin/clear-all")
def clear_all_route():
    """[Admin] Drop and recreate all collections."""
    clear_all_collections()
    return {"status": "success", "message": "All collections cleared."}