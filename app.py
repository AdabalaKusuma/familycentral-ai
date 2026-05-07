"""
app.py  –  Streamlit UI  (LangGraph-based, multi-collection + user-scoped).

Shows live LangGraph node execution for both ingest and query graphs,
with animated node progress indicators as each step completes.
"""

import json
import time
import streamlit as st

from rag_pipeline import (
    # graph runners
    extract_and_store_document,
    store_texts,
    store_json,
    search_and_answer,
    stream_ingest,
    stream_query,
    # stats / admin
    get_user_doc_count,
    clear_user_data,
    # constants
    COLLECTIONS,
    IngestState,
    QueryState,
)

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RAG · LangGraph Assistant",
    page_icon="🔗",
    layout="wide",
)

# ── Node metadata for progress UI ─────────────────────────────────────────────

INGEST_NODES = {
    "classify_document": ("🗂️",  "Classify Document"),
    "extract_content":   ("🔍",  "Azure Extraction"),
    "resolve_category":  ("📌",  "Resolve Category"),
    "mask_and_flatten":  ("🛡️",  "Mask & Flatten"),
    "embed_and_store":   ("💾",  "Embed & Store"),
}

QUERY_NODES = {
    "embed_query":      ("🔢", "Embed Query"),
    "retrieve_context": ("📚", "Retrieve Context"),
    "generate_answer":  ("🤖", "Generate Answer"),
}


def render_node_progress(node_order: dict, completed: list[str], active: str | None = None):
    """Render a horizontal progress strip showing graph node status."""
    cols = st.columns(len(node_order))
    for col, (node_key, (icon, label)) in zip(cols, node_order.items()):
        if node_key in completed:
            col.success(f"{icon} {label}")
        elif node_key == active:
            col.info(f"⏳ {label}")
        else:
            col.caption(f"○ {label}")


# ══════════════════════════════════════════════════════════════════════════════
# Header + User Identity
# ══════════════════════════════════════════════════════════════════════════════

st.title("🔗 RAG Document Assistant · LangGraph")

col_title, col_user = st.columns([4, 1])
with col_user:
    user_id = st.text_input(
        "👤 Your User ID",
        value=st.session_state.get("user_id", "user_001"),
        key="user_id_input",
        help="Each user's documents are stored and retrieved separately.",
    )
    st.session_state["user_id"] = user_id

with col_title:
    st.caption(
        f"Logged in as **{user_id}** · "
        "Powered by **LangGraph** state machines — watch each node execute live!"
    )

if not user_id.strip():
    st.error("Please enter a User ID to continue.")
    st.stop()

user_counts = get_user_doc_count(user_id)

# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header(f"📂 Data for **{user_id}**")

    m1, m2 = st.columns(2)
    m1.metric("🏥 Health",    user_counts["health"])
    m2.metric("🧾 Invoice",   user_counts["invoice"])
    m3, m4 = st.columns(2)
    m3.metric("🛡️ Insurance", user_counts["insurance"])
    m4.metric("📁 General",   user_counts["general"])
    st.info(f"Total: **{user_counts['total']}** documents")

    st.divider()

    # ── LangGraph legend ──────────────────────────────────────────────────────
    with st.expander("🔗 LangGraph Pipelines", expanded=False):
        st.markdown("**Ingest graph**")
        for icon, label in INGEST_NODES.values():
            st.caption(f"{icon} {label}")
        st.markdown("**Query graph**")
        for icon, label in QUERY_NODES.values():
            st.caption(f"{icon} {label}")

    st.divider()

    tab1, tab2, tab3 = st.tabs(["📎 Upload File", "📋 JSON", "📝 Text"])

    # ── Tab 1: File upload ────────────────────────────────────────────────────
    with tab1:
        st.subheader("Upload Document")

        doc_type = st.selectbox(
            "Document Type",
            options=["auto", "health", "invoice", "insurance", "id"],
            format_func=lambda x: {
                "auto":      "🔍 Auto Detect",
                "health":    "🏥 Health / Medical",
                "invoice":   "🧾 Invoice / Receipt",
                "insurance": "🛡️ Insurance Policy",
                "id":        "🪪 ID / Passport (Standard tier)",
            }[x],
        )

        uploaded_file = st.file_uploader(
            "Choose file",
            type=["pdf", "jpg", "jpeg", "png", "tiff", "bmp"],
        )

        if uploaded_file:
            st.info(f"**{uploaded_file.name}** ({uploaded_file.type})")

            if st.button("🔍 Extract & Store", use_container_width=True, type="primary"):

                st.markdown("**🔗 Ingest Graph — live node progress**")
                progress_placeholder = st.empty()
                completed_nodes: list[str] = []

                initial: IngestState = {
                    "file_bytes":        uploaded_file.read(),
                    "doc_type":          doc_type,
                    "user_id":           user_id,
                    "filename":          uploaded_file.name,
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

                final_state = None
                try:
                    for node_name, snapshot in stream_ingest(initial):
                        final_state = snapshot
                        with progress_placeholder.container():
                            render_node_progress(INGEST_NODES, completed_nodes, active=node_name)

                        time.sleep(0.15)   # brief pause so user can see the active highlight
                        completed_nodes.append(node_name)

                        with progress_placeholder.container():
                            render_node_progress(INGEST_NODES, completed_nodes)

                    # Final render (all done)
                    with progress_placeholder.container():
                        render_node_progress(INGEST_NODES, list(INGEST_NODES.keys()))

                    if final_state and final_state.get("error"):
                        st.error(f"Error: {final_state['error']}")
                    elif final_state:
                        st.success(
                            f"✅ Stored **{final_state.get('stored_count', 0)}** point(s) in "
                            f"**{final_state.get('collection')}** "
                            f"(detected: *{final_state.get('category_resolved')}*)"
                        )
                        if final_state.get("extracted"):
                            st.subheader("📋 Extracted JSON")
                            st.json(final_state["extracted"])
                        st.rerun()

                except Exception as exc:
                    st.error(f"Error: {exc}")

    # ── Tab 2: JSON ───────────────────────────────────────────────────────────
    with tab2:
        st.subheader("Paste JSON")

        json_category = st.selectbox(
            "Store in collection",
            options=list(COLLECTIONS.keys()),
            format_func=lambda x: {
                "health":    "🏥 Health",
                "invoice":   "🧾 Invoice",
                "insurance": "🛡️ Insurance",
                "general":   "📁 General",
            }[x],
            key="json_cat",
        )

        json_text = st.text_area(
            "Paste JSON here:",
            height=160,
            placeholder='{"patient": "John", "diagnosis": "Hypertension"}',
        )

        if st.button("➕ Add JSON", use_container_width=True):
            if json_text.strip():
                try:
                    data = json.loads(json_text)

                    with st.spinner("Running ingest graph…"):
                        final_state = store_json(
                            data=data,
                            user_id=user_id,
                            category=json_category,
                        )

                    st.markdown("**🔗 Nodes executed:**  " +
                                " → ".join(final_state.get("node_trace", [])))

                    if final_state.get("error"):
                        st.error(final_state["error"])
                    else:
                        st.success(
                            f"✅ Added {final_state.get('stored_count', 0)} record(s) "
                            f"to **{final_state.get('collection')}**!"
                        )
                        st.rerun()

                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON: {exc}")

    # ── Tab 3: Plain text ─────────────────────────────────────────────────────
    with tab3:
        st.subheader("Add Plain Text")

        text_category = st.selectbox(
            "Store in collection",
            options=list(COLLECTIONS.keys()),
            format_func=lambda x: {
                "health":    "🏥 Health",
                "invoice":   "🧾 Invoice",
                "insurance": "🛡️ Insurance",
                "general":   "📁 General",
            }[x],
            key="text_cat",
        )

        text_input = st.text_area(
            "One document per line:",
            height=130,
            placeholder="Patient: John Doe | Diagnosis: Hypertension",
        )

        if st.button("➕ Add Text", use_container_width=True):
            if text_input.strip():
                lines = [l.strip() for l in text_input.strip().splitlines() if l.strip()]

                with st.spinner("Running ingest graph…"):
                    final_state = store_texts(
                        texts=lines,
                        user_id=user_id,
                        category=text_category,
                    )

                st.markdown("**🔗 Nodes executed:**  " +
                            " → ".join(final_state.get("node_trace", [])))

                if final_state.get("error"):
                    st.error(final_state["error"])
                else:
                    st.success(f"✅ Added {final_state.get('stored_count', 0)} document(s)!")
                    st.rerun()

    st.divider()

    with st.expander("⚠️ Danger Zone"):
        st.warning(f"This will delete ALL documents for **{user_id}**.")
        if st.button("🗑️ Clear My Documents", use_container_width=True, type="secondary"):
            clear_user_data(user_id)
            st.success("✅ Your documents cleared!")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# Chat area
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.get("last_user_id") != user_id:
    st.session_state["messages"]     = []
    st.session_state["last_user_id"] = user_id

search_scope = st.radio(
    "🔎 Search in",
    options=["all"] + list(COLLECTIONS.keys()),
    format_func=lambda x: {
        "all":       "🌐 All",
        "health":    "🏥 Health",
        "invoice":   "🧾 Invoice",
        "insurance": "🛡️ Insurance",
        "general":   "📁 General",
    }.get(x, x),
    horizontal=True,
)

st.divider()

# Render chat history
for msg in st.session_state.get("messages", []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if "node_trace" in msg and msg["role"] == "assistant":
            st.caption("🔗 **Graph nodes:** " + " → ".join(msg["node_trace"]))

        if "context" in msg:
            with st.expander("📄 Retrieved Context"):
                for i, doc in enumerate(msg["context"], 1):
                    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                    c1.write(f"**Result {i}**")
                    c2.write(f"Score: `{doc['score']}`")
                    c3.write(f"Type: `{doc.get('doc_type', '?')}`")
                    c4.write(f"Coll: `{doc.get('collection', '?')}`")
                    if doc.get("original_json"):
                        st.json(doc["original_json"])
                    else:
                        st.write(f"> {doc['text']}")


# New message
if prompt := st.chat_input(f"Ask {user_id}'s documents anything…"):
    if user_counts["total"] == 0:
        st.warning("⚠️ No documents yet! Upload or add data from the sidebar.")
    else:
        st.session_state["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        category_filter = None if search_scope == "all" else search_scope

        with st.chat_message("assistant"):

            # ── Live query graph progress ─────────────────────────────────────
            st.markdown("**🔗 Query Graph — live node progress**")
            query_progress = st.empty()
            completed_query_nodes: list[str] = []
            final_query_state = None

            initial_q: QueryState = {
                "query":      prompt,
                "user_id":    user_id,
                "top_k":      5,
                "category":   category_filter,
                "embedding":  None,
                "context":    [],
                "answer":     None,
                "error":      None,
                "node_trace": [],
            }

            try:
                for node_name, snapshot in stream_query(initial_q):
                    final_query_state = snapshot
                    with query_progress.container():
                        render_node_progress(
                            QUERY_NODES,
                            completed_query_nodes,
                            active=node_name,
                        )
                    time.sleep(0.1)
                    completed_query_nodes.append(node_name)
                    with query_progress.container():
                        render_node_progress(QUERY_NODES, completed_query_nodes)

                # All nodes done
                with query_progress.container():
                    render_node_progress(QUERY_NODES, list(QUERY_NODES.keys()))

            except Exception as exc:
                st.error(f"Graph error: {exc}")
                final_query_state = None

            answer    = final_query_state.get("answer", "I don't have enough information.") if final_query_state else "Error running graph."
            context   = final_query_state.get("context", [])    if final_query_state else []
            node_trace = final_query_state.get("node_trace", []) if final_query_state else []

            st.markdown(answer)

            with st.expander("📄 Retrieved Context"):
                for i, doc in enumerate(context, 1):
                    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                    c1.write(f"**Result {i}**")
                    c2.write(f"Score: `{doc['score']}`")
                    c3.write(f"Type: `{doc.get('doc_type', '?')}`")
                    c4.write(f"Coll: `{doc.get('collection', '?')}`")
                    if doc.get("original_json"):
                        st.json(doc["original_json"])
                    else:
                        st.write(f"> {doc['text']}")

        st.session_state["messages"].append({
            "role":       "assistant",
            "content":    answer,
            "context":    context,
            "node_trace": node_trace,
        })