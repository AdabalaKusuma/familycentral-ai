"""
app.py  –  Streamlit UI (multi-collection + user-scoped).
"""

import json
import streamlit as st

from rag_pipeline import (
    extract_document,
    store_document,
    store_texts,
    store_json,
    search_qdrant,
    generate_answer,
    get_user_doc_count,
    clear_user_data,
    COLLECTIONS,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide",
)

# ── Session: user identity ─────────────────────────────────────────────────────
# In a real app this comes from your auth system (JWT, session cookie, etc.)
# Here we let the user type their ID at the top.

st.title("📄 RAG Document Assistant")

col_title, col_user = st.columns([4, 1])
with col_user:
    user_id = st.text_input(
        "👤 Your User ID",
        value=st.session_state.get("user_id", "user_001"),
        key="user_id_input",
        help="Each user's documents are stored and retrieved separately.",
    )
    # Persist in session so it survives reruns
    st.session_state["user_id"] = user_id

with col_title:
    st.caption(
        f"Logged in as **{user_id}** · "
        "Upload documents, paste JSON, or add text — then ask questions!"
    )

if not user_id.strip():
    st.error("Please enter a User ID to continue.")
    st.stop()

# ── Per-user doc counts ────────────────────────────────────────────────────────
user_counts = get_user_doc_count(user_id)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header(f"📂 Data for **{user_id}**")

    # Mini metrics per collection
    m1, m2 = st.columns(2)
    m1.metric("🏥 Health",    user_counts["health"])
    m2.metric("🧾 Invoice",   user_counts["invoice"])
    m3, m4 = st.columns(2)
    m3.metric("🛡️ Insurance", user_counts["insurance"])
    m4.metric("📁 General",   user_counts["general"])
    st.info(f"Total: **{user_counts['total']}** documents")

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
            help="'Auto' classifies the document by its content automatically.",
        )

        uploaded_file = st.file_uploader(
            "Choose file",
            type=["pdf", "jpg", "jpeg", "png", "tiff", "bmp"],
        )

        if uploaded_file:
            st.info(f"**{uploaded_file.name}** ({uploaded_file.type})")

            if st.button("🔍 Extract & Store", use_container_width=True, type="primary"):
                with st.spinner("Sending to Azure Document Intelligence…"):
                    try:
                        file_bytes = uploaded_file.read()
                        extracted  = extract_document(file_bytes, doc_type)

                        if not extracted:
                            st.error("No content could be extracted.")
                        else:
                            collection, category, count, flat = store_document(
                                extracted,
                                user_id=user_id,
                                filename=uploaded_file.name,
                                doc_type=doc_type,
                            )
                            st.success(
                                f"✅ Stored **{count}** point(s) in "
                                f"**{collection}** (detected: *{category}*)"
                            )
                            st.subheader("📋 Extracted JSON")
                            st.json(extracted)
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
                    data         = json.loads(json_text)
                    count, texts = store_json(data, user_id=user_id, category=json_category)
                    st.success(f"✅ Added {count} record(s) to **{COLLECTIONS[json_category]}**!")
                    with st.expander("Stored as"):
                        for t in texts:
                            st.code(t)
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
                count = store_texts(lines, user_id=user_id, category=text_category)
                st.success(f"✅ Added {count} document(s)!")
                st.rerun()

    st.divider()

    # ── Clear user data ───────────────────────────────────────────────────────
    with st.expander("⚠️ Danger Zone"):
        st.warning(f"This will delete ALL documents for **{user_id}**.")
        if st.button("🗑️ Clear My Documents", use_container_width=True, type="secondary"):
            clear_user_data(user_id)
            st.success("✅ Your documents cleared!")
            st.rerun()


# ── Chat area ──────────────────────────────────────────────────────────────────

# Reset chat history when user_id changes
if st.session_state.get("last_user_id") != user_id:
    st.session_state["messages"]      = []
    st.session_state["last_user_id"]  = user_id

# Search scope selector above chat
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

        if "context" in msg:
            with st.expander("📄 Retrieved Context"):
                for i, doc in enumerate(msg["context"], 1):
                    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                    c1.write(f"**Result {i}**")
                    c2.write(f"Score: `{doc['score']}`")
                    c3.write(f"Type: `{doc.get('doc_type','?')}`")
                    c4.write(f"Coll: `{doc.get('collection','?')}`")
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
            with st.spinner("Searching your documents…"):
                context = search_qdrant(
                    prompt,
                    user_id=user_id,
                    top_k=5,
                    category=category_filter,
                )

            with st.spinner("Generating answer…"):
                answer = generate_answer(prompt, context)

            st.markdown(answer)

            with st.expander("📄 Retrieved Context"):
                for i, doc in enumerate(context, 1):
                    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                    c1.write(f"**Result {i}**")
                    c2.write(f"Score: `{doc['score']}`")
                    c3.write(f"Type: `{doc.get('doc_type','?')}`")
                    c4.write(f"Coll: `{doc.get('collection','?')}`")
                    if doc.get("original_json"):
                        st.json(doc["original_json"])
                    else:
                        st.write(f"> {doc['text']}")

        st.session_state["messages"].append({
            "role":    "assistant",
            "content": answer,
            "context": context,
        })