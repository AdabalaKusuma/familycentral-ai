"""
rag_pipeline.py  –  LangGraph-based multi-collection, user-scoped RAG pipeline.

Graph Nodes:
  ┌─────────────────────────────────────────────────────────────────────┐
  │  INGEST GRAPH                    QUERY GRAPH                        │
  │  classify_document               embed_query                        │
  │       ↓                               ↓                            │
  │  extract_content              retrieve_context                      │
  │       ↓                               ↓                            │
  │  mask_and_flatten              generate_answer                      │
  │       ↓                                                             │
  │  embed_and_store                                                    │
  └─────────────────────────────────────────────────────────────────────┘

Collections:
  rag_health      → medical reports, prescriptions, health slips
  rag_invoice     → invoices, receipts, bills
  rag_insurance   → insurance policies, claim forms
  rag_general     → everything else / auto fallback

Every stored point is tagged with user_id.
All searches are filtered by user_id so users only see their own data.
"""

import os
import json
import uuid
import re
from typing import Optional, Any, TypedDict, Annotated
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
)
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────

VECTOR_SIZE = 1024

COLLECTIONS = {
    "health":    "rag_health",
    "invoice":   "rag_invoice",
    "insurance": "rag_insurance",
    "general":   "rag_general",
}

AZURE_MODEL_MAP = {
    "health":    "prebuilt-layout",
    "invoice":   "prebuilt-invoice",
    "insurance": "prebuilt-layout",
    "general":   "prebuilt-layout",
    "auto":      "prebuilt-layout",
    "id":        "prebuilt-idDocument",
}

CATEGORY_KEYWORDS = {
    "health": [
        "diagnosis", "prescription", "patient", "doctor", "hospital",
        "medicine", "blood", "test", "report", "clinic", "physician",
        "symptoms", "treatment", "discharge", "lab", "health",
    ],
    "invoice": [
        "invoice", "bill", "receipt", "total", "amount due", "payment",
        "subtotal", "tax", "qty", "quantity", "purchase", "order",
        "vendor", "supplier", "due date", "gst", "vat",
    ],
    "insurance": [
        "insurance", "policy", "premium", "claim", "coverage",
        "beneficiary", "insured", "deductible", "underwriter",
        "maturity", "sum assured", "nominee", "expiry",
    ],
}


# ── Clients ────────────────────────────────────────────────────────────────────

print("[pipeline] Loading embedding model…")
embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5")
print("[pipeline] Embedding model ready.")

qdrant = QdrantClient(
    host=os.getenv("QDRANT_HOST", "localhost"),
    port=int(os.getenv("QDRANT_PORT", "6333")),
)

for _name in COLLECTIONS.values():
    if not qdrant.collection_exists(_name):
        qdrant.create_collection(
            collection_name=_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"[pipeline] Collection '{_name}' created.")
    else:
        print(f"[pipeline] Collection '{_name}' exists.")

doc_client = DocumentIntelligenceClient(
    endpoint=os.getenv("DOCUMENT_INTELLIGENCE_ENDPOINT"),
    credential=AzureKeyCredential(os.getenv("DOCUMENT_INTELLIGENCE_KEY")),
)
print("[pipeline] Azure Document Intelligence client ready.")


# ══════════════════════════════════════════════════════════════════════════════
# State Schemas
# ══════════════════════════════════════════════════════════════════════════════

class IngestState(TypedDict):
    """State flowing through the document ingestion graph."""
    # inputs
    file_bytes:  Optional[bytes]
    doc_type:    str                   # auto | health | invoice | insurance | id
    user_id:     str
    filename:    str
    raw_texts:   Optional[list[str]]   # for plain-text or JSON ingestion
    raw_json:    Optional[Any]         # for JSON ingestion
    category:    Optional[str]         # explicit category override

    # intermediate / outputs
    extracted:   Optional[dict]        # Azure extraction result
    category_resolved: Optional[str]   # final resolved category
    collection:  Optional[str]         # Qdrant collection name
    flat_text:   Optional[str]
    masked_text: Optional[str]
    stored_count: int
    error:       Optional[str]
    node_trace:  list[str]             # which nodes ran (for UI streaming)


class QueryState(TypedDict):
    """State flowing through the query / answer graph."""
    # inputs
    query:    str
    user_id:  str
    top_k:    int
    category: Optional[str]

    # intermediate / outputs
    embedding:   Optional[list[float]]
    context:     list[dict]
    answer:      Optional[str]
    error:       Optional[str]
    node_trace:  list[str]


# ══════════════════════════════════════════════════════════════════════════════
# Shared Helpers
# ══════════════════════════════════════════════════════════════════════════════

def mask_sensitive_text(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b",     "***-**-****",    text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL_MASKED]", text)
    text = re.sub(r"\b\d{8,16}\b",               "[ID_MASKED]",    text)
    return text


def flatten_json(data: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten_json(value, full_key))
        elif isinstance(value, list):
            result[full_key] = ", ".join(str(v) for v in value)
        else:
            result[full_key] = value
    return result


def dict_to_flat_text(data: dict) -> str:
    return " | ".join(f"{k}: {v}" for k, v in flatten_json(data).items())


def auto_classify(text: str) -> str:
    text_lower = text.lower()
    scores = {category: 0 for category in CATEGORY_KEYWORDS}
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[category] += 1
    best       = max(scores, key=scores.get)
    best_score = scores[best]
    print(f"[pipeline] Auto-classify scores: {scores} → '{best}' (score={best_score})")
    return best if best_score >= 2 else "general"


def user_filter(user_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    )


def _embed_and_store(texts: list, payloads: list, collection_name: str) -> int:
    if not texts:
        return 0
    embeddings = embedding_model.encode(texts, normalize_embeddings=True)
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload=payload,
        )
        for emb, payload in zip(embeddings, payloads)
    ]
    qdrant.upsert(collection_name=collection_name, points=points)
    return len(points)


# ══════════════════════════════════════════════════════════════════════════════
# INGEST GRAPH  –  Nodes
# ══════════════════════════════════════════════════════════════════════════════

def node_classify_document(state: IngestState) -> IngestState:
    """
    Determine the target collection.
    For file ingestion: defer until after extraction (returns 'pending').
    For text/JSON ingestion: resolve immediately from the 'category' field.
    """
    trace = state.get("node_trace", []) + ["classify_document"]

    # Text / JSON paths – category already known
    if state.get("raw_texts") or state.get("raw_json") is not None:
        cat = state.get("category") or "general"
        return {
            **state,
            "category_resolved": cat,
            "collection": COLLECTIONS.get(cat, COLLECTIONS["general"]),
            "node_trace": trace,
        }

    # File path – we need extracted text first; mark as pending
    return {**state, "category_resolved": "pending", "node_trace": trace}


def node_extract_content(state: IngestState) -> IngestState:
    """Call Azure Document Intelligence to extract structured data from file bytes."""
    trace = state.get("node_trace", []) + ["extract_content"]

    # Skip for non-file ingestion paths
    if not state.get("file_bytes"):
        return {**state, "node_trace": trace}

    doc_type  = state.get("doc_type", "auto")
    preferred = AZURE_MODEL_MAP.get(doc_type, "prebuilt-layout")
    chain     = [preferred, "prebuilt-layout", "prebuilt-read"]
    seen, models_to_try = set(), []
    for m in chain:
        if m not in seen:
            models_to_try.append(m)
            seen.add(m)

    result, last_error = None, None
    for model_id in models_to_try:
        try:
            print(f"[pipeline] Trying Azure model: {model_id}")
            poller = doc_client.begin_analyze_document(
                model_id=model_id,
                body=state["file_bytes"],
                content_type="application/octet-stream",
            )
            result = poller.result()
            print(f"[pipeline] Azure success with model: {model_id}")
            break
        except Exception as exc:
            print(f"[pipeline] Model '{model_id}' failed: {exc}")
            last_error = exc

    if result is None:
        return {
            **state,
            "error": f"All Azure models failed. Last error: {last_error}",
            "node_trace": trace,
        }

    extracted: dict = {}

    if result.documents:
        for doc in result.documents:
            if doc.fields:
                for field_name, field_value in doc.fields.items():
                    if not field_value:
                        continue
                    content = (
                        getattr(field_value, "content",       None)
                        or getattr(field_value, "value_string", None)
                        or str(getattr(field_value, "value",   "") or "")
                    )
                    if content and content != "None":
                        extracted[field_name] = content.strip()

    if not extracted and result.key_value_pairs:
        for kv in result.key_value_pairs:
            if kv.key and kv.value:
                key   = kv.key.content.strip().replace(" ", "_").lower()
                value = kv.value.content.strip()
                if key and value:
                    extracted[key] = value

    if not extracted and result.content:
        extracted["raw_text"] = result.content

    return {**state, "extracted": extracted, "node_trace": trace}


def node_resolve_category(state: IngestState) -> IngestState:
    """
    After extraction, resolve the final category and collection.
    Only relevant for the file-upload path (category_resolved == 'pending').
    """
    trace = state.get("node_trace", []) + ["resolve_category"]

    if state.get("category_resolved") != "pending":
        return {**state, "node_trace": trace}

    doc_type  = state.get("doc_type", "auto")
    extracted = state.get("extracted") or {}
    flat      = dict_to_flat_text(extracted) if extracted else ""

    if doc_type == "auto":
        cat = auto_classify(flat)
    elif doc_type in COLLECTIONS:
        cat = doc_type
    else:
        cat = "general"

    return {
        **state,
        "category_resolved": cat,
        "collection": COLLECTIONS[cat],
        "node_trace": trace,
    }


def node_mask_and_flatten(state: IngestState) -> IngestState:
    """Flatten extracted dict (or raw texts/JSON) and mask PII."""
    trace = state.get("node_trace", []) + ["mask_and_flatten"]

    # ── File path ──────────────────────────────────────────────────────────
    if state.get("extracted"):
        flat   = dict_to_flat_text(state["extracted"])
        masked = mask_sensitive_text(flat)
        return {**state, "flat_text": flat, "masked_text": masked, "node_trace": trace}

    # ── JSON path ──────────────────────────────────────────────────────────
    if state.get("raw_json") is not None:
        items  = state["raw_json"] if isinstance(state["raw_json"], list) else [state["raw_json"]]
        texts  = []
        for item in items:
            if isinstance(item, dict):
                texts.append(mask_sensitive_text(dict_to_flat_text(item)))
        return {**state, "masked_text": "\n".join(texts), "node_trace": trace}

    # ── Text path ──────────────────────────────────────────────────────────
    if state.get("raw_texts"):
        masked_lines = [mask_sensitive_text(t) for t in state["raw_texts"]]
        return {**state, "masked_text": "\n".join(masked_lines), "node_trace": trace}

    return {**state, "node_trace": trace}


def node_embed_and_store(state: IngestState) -> IngestState:
    """Encode text(s) and upsert into the correct Qdrant collection."""
    trace = state.get("node_trace", []) + ["embed_and_store"]

    if state.get("error"):
        return {**state, "node_trace": trace}

    collection = state.get("collection") or COLLECTIONS["general"]
    user_id    = state["user_id"]
    category   = state.get("category_resolved", "general")
    count      = 0

    # ── File path ──────────────────────────────────────────────────────────
    if state.get("masked_text") and state.get("extracted"):
        masked   = state["masked_text"]
        payload  = {
            "text":          masked,
            "original_json": json.dumps(state["extracted"]),
            "type":          "document",
            "source":        state.get("filename", ""),
            "doc_type":      category,
            "user_id":       user_id,
        }
        count = _embed_and_store([masked], [payload], collection)

    # ── JSON path ──────────────────────────────────────────────────────────
    elif state.get("raw_json") is not None:
        items   = state["raw_json"] if isinstance(state["raw_json"], list) else [state["raw_json"]]
        texts, payloads = [], []
        for item in items:
            if not isinstance(item, dict):
                continue
            masked = mask_sensitive_text(dict_to_flat_text(item))
            texts.append(masked)
            payloads.append({
                "text":          masked,
                "original_json": json.dumps(item),
                "type":          "json",
                "source":        "manual",
                "doc_type":      category,
                "user_id":       user_id,
            })
        count = _embed_and_store(texts, payloads, collection)

    # ── Text path ──────────────────────────────────────────────────────────
    elif state.get("raw_texts"):
        texts    = state["raw_texts"]
        payloads = [
            {
                "text":          mask_sensitive_text(t),
                "original_json": None,
                "type":          "text",
                "source":        "manual",
                "doc_type":      category,
                "user_id":       user_id,
            }
            for t in texts
        ]
        count = _embed_and_store(texts, payloads, collection)

    return {**state, "stored_count": count, "node_trace": trace}


# ── Conditional edge: skip extraction if no file bytes ────────────────────────

def should_extract(state: IngestState) -> str:
    return "extract_content" if state.get("file_bytes") else "mask_and_flatten"


# ── Build INGEST graph ─────────────────────────────────────────────────────────

def _build_ingest_graph() -> Any:
    g = StateGraph(IngestState)

    g.add_node("classify_document",  node_classify_document)
    g.add_node("extract_content",    node_extract_content)
    g.add_node("resolve_category",   node_resolve_category)
    g.add_node("mask_and_flatten",   node_mask_and_flatten)
    g.add_node("embed_and_store",    node_embed_and_store)

    g.set_entry_point("classify_document")

    # classify → branch (extract for files, skip for text/json)
    g.add_conditional_edges(
        "classify_document",
        should_extract,
        {
            "extract_content": "extract_content",
            "mask_and_flatten": "mask_and_flatten",
        },
    )

    g.add_edge("extract_content",  "resolve_category")
    g.add_edge("resolve_category", "mask_and_flatten")
    g.add_edge("mask_and_flatten", "embed_and_store")
    g.add_edge("embed_and_store",  END)

    return g.compile()


ingest_graph = _build_ingest_graph()


# ══════════════════════════════════════════════════════════════════════════════
# QUERY GRAPH  –  Nodes
# ══════════════════════════════════════════════════════════════════════════════

def node_embed_query(state: QueryState) -> QueryState:
    """Embed the user query with BGE instruction prefix."""
    trace = state.get("node_trace", []) + ["embed_query"]
    prefixed  = f"Represent this sentence for searching relevant passages: {state['query']}"
    embedding = embedding_model.encode(prefixed, normalize_embeddings=True)
    return {**state, "embedding": embedding.tolist(), "node_trace": trace}


def node_retrieve_context(state: QueryState) -> QueryState:
    """Search Qdrant across one or all collections, filtered by user_id."""
    trace   = state.get("node_trace", []) + ["retrieve_context"]
    qfilter = user_filter(state["user_id"])
    top_k   = state.get("top_k", 5)
    cat     = state.get("category")

    collections_to_search = (
        {cat: COLLECTIONS[cat]} if cat and cat in COLLECTIONS else COLLECTIONS
    )

    all_results = []
    for coll_cat, coll_name in collections_to_search.items():
        try:
            hits = qdrant.query_points(
                collection_name=coll_name,
                query=state["embedding"],
                query_filter=qfilter,
                limit=top_k,
            ).points
            for r in hits:
                all_results.append({
                    "text":          r.payload.get("text"),
                    "score":         round(r.score, 4),
                    "source":        r.payload.get("source", ""),
                    "doc_type":      r.payload.get("doc_type", coll_cat),
                    "collection":    coll_name,
                    "user_id":       r.payload.get("user_id"),
                    "page":          r.payload.get("page"),
                    "original_json": json.loads(r.payload["original_json"])
                                     if r.payload.get("original_json") else None,
                })
        except Exception as exc:
            print(f"[pipeline] Search failed in '{coll_name}': {exc}")

    all_results.sort(key=lambda x: x["score"], reverse=True)
    return {**state, "context": all_results[:top_k], "node_trace": trace}


def node_generate_answer(state: QueryState) -> QueryState:
    """Generate a grounded answer using Ollama + retrieved context."""
    import ollama

    trace = state.get("node_trace", []) + ["generate_answer"]

    if not state.get("context"):
        return {
            **state,
            "answer": "I don't have enough information to answer that.",
            "node_trace": trace,
        }

    context_str = "\n".join(f"- {doc['text']}" for doc in state["context"])
    prompt = (
        "You are a helpful assistant. Answer using ONLY the context below.\n"
        "If the answer is not in the context, say \"I don't have enough information.\"\n\n"
        f"Context:\n{context_str}\n\nQuestion: {state['query']}\nAnswer:"
    )
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )
    return {
        **state,
        "answer": response["message"]["content"],
        "node_trace": trace,
    }


# ── Build QUERY graph ──────────────────────────────────────────────────────────

def _build_query_graph() -> Any:
    g = StateGraph(QueryState)

    g.add_node("embed_query",       node_embed_query)
    g.add_node("retrieve_context",  node_retrieve_context)
    g.add_node("generate_answer",   node_generate_answer)

    g.set_entry_point("embed_query")
    g.add_edge("embed_query",      "retrieve_context")
    g.add_edge("retrieve_context", "generate_answer")
    g.add_edge("generate_answer",  END)

    return g.compile()


query_graph = _build_query_graph()


# ══════════════════════════════════════════════════════════════════════════════
# Public API  –  thin wrappers around the graphs
# ══════════════════════════════════════════════════════════════════════════════

def extract_and_store_document(
    file_bytes: bytes,
    user_id:    str,
    filename:   str  = "",
    doc_type:   str  = "auto",
) -> dict:
    """Run the ingest graph for a file upload. Returns final state."""
    initial: IngestState = {
        "file_bytes":        file_bytes,
        "doc_type":          doc_type,
        "user_id":           user_id,
        "filename":          filename,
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
    return ingest_graph.invoke(initial)


def store_texts(texts: list[str], user_id: str, category: str = "general") -> dict:
    """Run the ingest graph for plain-text documents."""
    initial: IngestState = {
        "file_bytes":        None,
        "doc_type":          "auto",
        "user_id":           user_id,
        "filename":          "",
        "raw_texts":         texts,
        "raw_json":          None,
        "category":          category,
        "extracted":         None,
        "category_resolved": None,
        "collection":        None,
        "flat_text":         None,
        "masked_text":       None,
        "stored_count":      0,
        "error":             None,
        "node_trace":        [],
    }
    return ingest_graph.invoke(initial)


def store_json(data, user_id: str, category: str = "general") -> dict:
    """Run the ingest graph for JSON data."""
    initial: IngestState = {
        "file_bytes":        None,
        "doc_type":          "auto",
        "user_id":           user_id,
        "filename":          "",
        "raw_texts":         None,
        "raw_json":          data,
        "category":          category,
        "extracted":         None,
        "category_resolved": None,
        "collection":        None,
        "flat_text":         None,
        "masked_text":       None,
        "stored_count":      0,
        "error":             None,
        "node_trace":        [],
    }
    return ingest_graph.invoke(initial)


def search_and_answer(
    query:    str,
    user_id:  str,
    top_k:    int  = 5,
    category: str  = None,
) -> dict:
    """Run the full query graph (embed → retrieve → generate). Returns final state."""
    initial: QueryState = {
        "query":     query,
        "user_id":   user_id,
        "top_k":     top_k,
        "category":  category,
        "embedding": None,
        "context":   [],
        "answer":    None,
        "error":     None,
        "node_trace": [],
    }
    return query_graph.invoke(initial)


def search_only(
    query:    str,
    user_id:  str,
    top_k:    int  = 5,
    category: str  = None,
) -> list[dict]:
    """Embed + retrieve only (no generation). Returns context list."""
    initial: QueryState = {
        "query":     query,
        "user_id":   user_id,
        "top_k":     top_k,
        "category":  category,
        "embedding": None,
        "context":   [],
        "answer":    None,
        "error":     None,
        "node_trace": [],
    }
    # Run only first two nodes
    state = node_embed_query(initial)
    state = node_retrieve_context(state)
    return state["context"]


# ── Streaming helper (yields node name + partial state) ───────────────────────

def stream_ingest(initial: IngestState):
    """Yield (node_name, state_snapshot) tuples as the ingest graph runs."""
    for step in ingest_graph.stream(initial):
        for node_name, state_snapshot in step.items():
            yield node_name, state_snapshot


def stream_query(initial: QueryState):
    """Yield (node_name, state_snapshot) tuples as the query graph runs."""
    for step in query_graph.stream(initial):
        for node_name, state_snapshot in step.items():
            yield node_name, state_snapshot


# ── Stats helpers ──────────────────────────────────────────────────────────────

def get_user_doc_count(user_id: str) -> dict:
    counts  = {}
    qfilter = user_filter(user_id)
    for cat, coll_name in COLLECTIONS.items():
        try:
            result      = qdrant.count(collection_name=coll_name, count_filter=qfilter, exact=True)
            counts[cat] = result.count
        except Exception:
            counts[cat] = 0
    counts["total"] = sum(counts.values())
    return counts


def get_all_doc_counts() -> dict:
    counts = {}
    for cat, coll_name in COLLECTIONS.items():
        try:
            counts[cat] = qdrant.get_collection(coll_name).points_count
        except Exception:
            counts[cat] = 0
    counts["total"] = sum(counts.values())
    return counts


def clear_user_data(user_id: str) -> dict:
    deleted = {}
    for cat, coll_name in COLLECTIONS.items():
        try:
            qdrant.delete(
                collection_name=coll_name,
                points_selector=Filter(
                    must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
                ),
            )
            deleted[cat] = True
        except Exception as exc:
            deleted[cat] = str(exc)
    return deleted


def clear_all_collections() -> None:
    for coll_name in COLLECTIONS.values():
        qdrant.delete_collection(coll_name)
        qdrant.create_collection(
            collection_name=coll_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    print("[pipeline] All collections cleared and recreated.")