"""
rag_pipeline.py  –  Multi-collection, user-scoped RAG pipeline.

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
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────

VECTOR_SIZE = 1024

# Collection names per document category
COLLECTIONS = {
    "health":    "rag_health",
    "invoice":   "rag_invoice",
    "insurance": "rag_insurance",
    "general":   "rag_general",
}

# Azure model per doc_type (Free tier: layout/read only; Standard: all)
AZURE_MODEL_MAP = {
    "health":    "prebuilt-layout",
    "invoice":   "prebuilt-invoice",
    "insurance": "prebuilt-layout",
    "general":   "prebuilt-layout",
    "auto":      "prebuilt-layout",
    # IDs / passports (Standard tier)
    "id":        "prebuilt-idDocument",
}

# Keywords used to auto-classify a document into a category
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

# Ensure all collections exist on startup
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


# ── Helpers ────────────────────────────────────────────────────────────────────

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
    """
    Score extracted text against keyword lists.
    Returns the best-matching category or 'general' if nothing matches well.
    """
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


def resolve_collection(doc_type: str, extracted_text: str = "") -> str:
    """
    Map a doc_type string to a Qdrant collection name.
    If doc_type is 'auto', classify using keywords.
    """
    if doc_type == "auto":
        category = auto_classify(extracted_text)
    elif doc_type in COLLECTIONS:
        category = doc_type
    else:
        category = "general"

    collection = COLLECTIONS[category]
    print(f"[pipeline] Routing doc_type='{doc_type}' → collection='{collection}'")
    return collection, category


def user_filter(user_id: str) -> Filter:
    """Build a Qdrant filter that restricts results to a single user."""
    return Filter(
        must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    )


# ── Core: embed & store ────────────────────────────────────────────────────────

def embed_and_store(
    texts: list,
    payloads: list,
    collection_name: str,
) -> int:
    """Encode texts and upsert into the specified collection."""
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


# ── Azure extraction ───────────────────────────────────────────────────────────

def extract_document(file_bytes: bytes, doc_type: str = "auto") -> dict:
    """
    Extract structured data from file_bytes via Azure Document Intelligence.
    Falls back through prebuilt-layout → prebuilt-read on model errors.
    """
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
                body=file_bytes,
                content_type="application/octet-stream",
            )
            result = poller.result()
            print(f"[pipeline] Azure success with model: {model_id}")
            break
        except Exception as exc:
            print(f"[pipeline] Model '{model_id}' failed: {exc}")
            last_error = exc

    if result is None:
        raise RuntimeError(
            f"All Azure models failed. Last error: {last_error}\n"
            "Free (F0) tier only supports prebuilt-read and prebuilt-layout."
        )

    extracted: dict = {}

    # 1) Structured fields (invoices, ID docs)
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

    # 2) Key-value pairs
    if not extracted and result.key_value_pairs:
        for kv in result.key_value_pairs:
            if kv.key and kv.value:
                key   = kv.key.content.strip().replace(" ", "_").lower()
                value = kv.value.content.strip()
                if key and value:
                    extracted[key] = value

    # 3) Raw text fallback
    if not extracted and result.content:
        extracted["raw_text"] = result.content

    return extracted


# ── Storage helpers (all require user_id) ─────────────────────────────────────

def store_document(
    extracted: dict,
    user_id:   str,
    filename:  str  = "",
    doc_type:  str  = "auto",
) -> tuple:
    """
    Flatten extracted dict, auto-route to correct collection, store with user_id.
    Returns (collection_name, category, points_stored, flat_text).
    """
    flat    = dict_to_flat_text(extracted)
    masked  = mask_sensitive_text(flat)

    collection, category = resolve_collection(doc_type, masked)

    payload = {
        "text":          masked,
        "original_json": json.dumps(extracted),
        "type":          "document",
        "source":        filename,
        "doc_type":      category,
        "user_id":       user_id,
    }
    count = embed_and_store([masked], [payload], collection)
    return collection, category, count, masked


def store_texts(texts: list, user_id: str, category: str = "general") -> int:
    """Store plain text strings under the given user and category."""
    collection = COLLECTIONS.get(category, COLLECTIONS["general"])
    payloads   = [
        {
            "text":          t,
            "original_json": None,
            "type":          "text",
            "source":        "manual",
            "doc_type":      category,
            "user_id":       user_id,
        }
        for t in texts
    ]
    return embed_and_store(texts, payloads, collection)


def store_json(data, user_id: str, category: str = "general") -> tuple:
    """Store JSON records under the given user and category."""
    collection = COLLECTIONS.get(category, COLLECTIONS["general"])
    items      = data if isinstance(data, list) else [data]
    texts, payloads = [], []

    for item in items:
        if not isinstance(item, dict):
            continue
        flat   = dict_to_flat_text(item)
        masked = mask_sensitive_text(flat)
        texts.append(masked)
        payloads.append({
            "text":          masked,
            "original_json": json.dumps(item),
            "type":          "json",
            "source":        "manual",
            "doc_type":      category,
            "user_id":       user_id,
        })

    count = embed_and_store(texts, payloads, collection)
    return count, texts


# ── Search (always filtered by user_id) ───────────────────────────────────────

def search_qdrant(
    query:      str,
    user_id:    str,
    top_k:      int  = 5,
    category:   str  = None,   # None = search all collections
) -> list:
    """
    Search for query across collection(s), restricted to user_id.

    If category is given, search only that collection.
    Otherwise search all 4 collections and merge by score.
    """
    prefixed  = f"Represent this sentence for searching relevant passages: {query}"
    embedding = embedding_model.encode(prefixed, normalize_embeddings=True)
    qfilter   = user_filter(user_id)

    if category and category in COLLECTIONS:
        collections_to_search = {category: COLLECTIONS[category]}
    else:
        collections_to_search = COLLECTIONS

    all_results = []

    for cat, coll_name in collections_to_search.items():
        try:
            hits = qdrant.query_points(
                collection_name=coll_name,
                query=embedding.tolist(),
                query_filter=qfilter,
                limit=top_k,
            ).points

            for r in hits:
                all_results.append({
                    "text":          r.payload.get("text"),
                    "score":         round(r.score, 4),
                    "source":        r.payload.get("source", ""),
                    "doc_type":      r.payload.get("doc_type", cat),
                    "collection":    coll_name,
                    "user_id":       r.payload.get("user_id"),
                    "page":          r.payload.get("page"),
                    "original_json": json.loads(r.payload["original_json"])
                                     if r.payload.get("original_json") else None,
                })
        except Exception as exc:
            print(f"[pipeline] Search failed in '{coll_name}': {exc}")

    # Sort merged results by score descending, return top_k
    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results[:top_k]


def generate_answer(query: str, context_docs: list) -> str:
    import ollama
    context = "\n".join(f"- {doc['text']}" for doc in context_docs)
    prompt  = (
        "You are a helpful assistant. Answer using ONLY the context below.\n"
        "If the answer is not in the context, say \"I don't have enough information.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


# ── Per-user stats ─────────────────────────────────────────────────────────────

def get_user_doc_count(user_id: str) -> dict:
    """Return document counts per collection for a specific user."""
    counts = {}
    qfilter = user_filter(user_id)
    for cat, coll_name in COLLECTIONS.items():
        try:
            result = qdrant.count(
                collection_name=coll_name,
                count_filter=qfilter,
                exact=True,
            )
            counts[cat] = result.count
        except Exception:
            counts[cat] = 0
    counts["total"] = sum(counts.values())
    return counts


def get_all_doc_counts() -> dict:
    """Return total document counts per collection (all users)."""
    counts = {}
    for cat, coll_name in COLLECTIONS.items():
        try:
            counts[cat] = qdrant.get_collection(coll_name).points_count
        except Exception:
            counts[cat] = 0
    counts["total"] = sum(counts.values())
    return counts


def clear_user_data(user_id: str) -> dict:
    """Delete all points belonging to user_id across all collections."""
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
    """Drop and recreate all collections (admin only)."""
    for coll_name in COLLECTIONS.values():
        qdrant.delete_collection(coll_name)
        qdrant.create_collection(
            collection_name=coll_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    print("[pipeline] All collections cleared and recreated.")