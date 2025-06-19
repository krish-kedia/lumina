import streamlit as st
import os
import html as html_module
import pandas as pd
from pypdf import PdfReader

# Centralised logging — must run before src imports (which have side effects)
from logging_config import setup_logging
setup_logging()

import dotenv
dotenv.load_dotenv()

from src.retriever.initialise import vector_db, ingest_single_document
from src.utils.documentInfo import documentInfo
from src.retriever.create_retriever import CreateRetriever
from src.chains.document_qa_chain import DocumentQAChain

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lumina — AI Document Intelligence",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero header ── */
    .lumina-hero {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    .lumina-title {
        font-size: 3.2em;
        font-weight: 700;
        background: linear-gradient(135deg, #7C3AED 0%, #6366F1 50%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        letter-spacing: -1px;
    }
    .lumina-tagline {
        font-size: 1.15em;
        color: #94A3B8;
        margin-top: 0.4rem;
        font-weight: 400;
    }

    /* ── Search box ── */
    .stTextInput > div > div > input {
        background-color: #1A1A2E !important;
        border: 1.5px solid #7C3AED !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
        font-size: 1.05em !important;
        padding: 0.75rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #A78BFA !important;
        box-shadow: 0 0 0 3px rgba(124,58,237,0.25) !important;
    }

    /* ── Document result card ── */
    .doc-card {
        background: linear-gradient(145deg, #1A1A2E, #1E1B3A);
        border: 1px solid #312E81;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        cursor: pointer;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        text-decoration: none;
        display: block;
        color: inherit;
    }
    .doc-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.25);
        border-color: #7C3AED;
    }
    .doc-card-title { font-size: 1.05em; font-weight: 600; color: #E2E8F0; margin-bottom: 0.3rem; }
    .doc-card-snippet { font-size: 0.9em; color: #94A3B8; line-height: 1.6; margin-bottom: 0.6rem; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
    .doc-card-meta { font-size: 0.78em; color: #6366F1; display: flex; gap: 1rem; flex-wrap: wrap; }
    .doc-card-score { color: #38BDF8; }

    /* ── Relevance bar ── */
    .relevance-bar-wrap { margin-top: 0.4rem; }
    .relevance-label { font-size: 0.75em; color: #64748B; margin-bottom: 2px; }
    .relevance-bar-bg { background: #1E293B; border-radius: 999px; height: 6px; overflow: hidden; }
    .relevance-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7C3AED, #38BDF8); }

    /* ── Chat bubbles ── */
    .chat-wrap { height: 520px; overflow-y: auto; border: 1px solid #312E81; border-radius: 16px; padding: 1rem; background: #0F0F1A; }
    .bubble-user { display: flex; justify-content: flex-end; margin-bottom: 0.6rem; }
    .bubble-user-inner { background: linear-gradient(135deg, #7C3AED, #6366F1); color: #fff; border-radius: 16px 16px 4px 16px; padding: 0.7rem 1rem; max-width: 78%; font-size: 0.92em; line-height: 1.5; }
    .bubble-ai { display: flex; justify-content: flex-start; margin-bottom: 0.6rem; }
    .bubble-ai-inner { background: #1E1B3A; color: #E2E8F0; border: 1px solid #312E81; border-radius: 16px 16px 16px 4px; padding: 0.7rem 1rem; max-width: 78%; font-size: 0.92em; line-height: 1.5; }

    /* ── Sidebar upload panel ── */
    .upload-header { font-size: 0.85em; font-weight: 600; color: #7C3AED; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem; }

    /* ── Section headers ── */
    .section-header { font-size: 1.35em; font-weight: 600; color: #E2E8F0; margin: 1.2rem 0 0.8rem 0; }

    /* ── Pill tag ── */
    .pill { display: inline-block; background: #1E1B3A; border: 1px solid #4C1D95; color: #A78BFA; border-radius: 999px; padding: 2px 10px; font-size: 0.75em; margin: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Singleton retriever ───────────────────────────────────────────────────────
@st.cache_resource
def get_retriever():
    ri = CreateRetriever(vector_db)
    return ri.get_retriever()

retriever = get_retriever()


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_document_list(directory: str = "data") -> list[str]:
    if not os.path.exists(directory):
        return []
    return [f for f in os.listdir(directory) if f.endswith((".csv", ".pdf"))]


def get_doc_meta(filename: str) -> dict:
    info = next(
        (i for i in documentInfo if i["filename"] == f"data/{filename}"),
        None,
    )
    return info or {"keywords": [], "classification": "Unknown"}




def read_csv_document(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def read_pdf_document(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(p.extract_text() or "" for p in reader.pages)


def relevance_badge(score: float) -> str:
    if score >= 0.75:
        return "🟢 High"
    elif score >= 0.45:
        return "🟡 Medium"
    return "🔴 Low"


def invoke_retriever(query: str):
    return retriever.invoke(query)


# ── Chat helpers ──────────────────────────────────────────────────────────────
def init_chat():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "ai",
                "text": "Hi! I'm **Lumina** ✨ — ask me anything about this document.",
            }
        ]
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None


def render_chat():
    msgs_html = '<div class="chat-wrap" id="chat-area">'
    for msg in st.session_state.chat_history:
        safe_text = html_module.escape(msg["text"])
        if msg["role"] == "user":
            msgs_html += f'<div class="bubble-user"><div class="bubble-user-inner">{safe_text}</div></div>'
        else:
            msgs_html += f'<div class="bubble-ai"><div class="bubble-ai-inner">{safe_text}</div></div>'
    msgs_html += "</div>"
    st.markdown(msgs_html, unsafe_allow_html=True)
    # Auto-scroll
    st.markdown(
        "<script>setTimeout(()=>{const c=document.getElementById('chat-area');if(c)c.scrollTop=c.scrollHeight;},400);</script>",
        unsafe_allow_html=True,
    )


def send_message(user_msg: str, chain: DocumentQAChain):
    st.session_state.chat_history.append({"role": "user", "text": user_msg})
    with st.spinner("Lumina is thinking…"):
        answer = chain.invoke_chain(user_msg)
    st.session_state.chat_history.append({"role": "ai", "text": answer})


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## ✨ Lumina")
        st.caption("AI Document Intelligence")
        st.divider()

        # ── Upload panel ──
        st.markdown('<p class="upload-header">📤 Upload a Document</p>', unsafe_allow_html=True)

        # Track which files we've already indexed this session (name + size fingerprint)
        if "_uploaded_file_ids" not in st.session_state:
            st.session_state["_uploaded_file_ids"] = set()

        uploaded = st.file_uploader(
            "Drag & drop or browse",
            type=["pdf", "csv"],
            label_visibility="collapsed",
            key="sidebar_uploader",
        )
        if uploaded is not None:
            # Use name + size as a unique fingerprint for this file
            file_id = f"{uploaded.name}_{uploaded.size}"
            if file_id not in st.session_state["_uploaded_file_ids"]:
                st.session_state["_uploaded_file_ids"].add(file_id)
                _handle_upload(uploaded)

        st.divider()

        # ── Document list ──
        st.markdown("**📚 Your Documents**")
        docs = get_document_list()
        if not docs:
            st.caption("No documents yet. Upload one above!")
        else:
            for doc in docs:
                meta = get_doc_meta(doc)
                keywords = ", ".join(meta.get("keywords", [])[:3])
                tag = meta.get("classification", "")
                url = f"?page=details&doc={doc}"
                with st.expander(f"📄 {doc}", expanded=False):
                    if tag:
                        st.markdown(f'<span class="pill">{tag}</span>', unsafe_allow_html=True)
                    if keywords:
                        st.caption(f"**Keywords:** {keywords}")
                    st.link_button("Open & Chat →", url, use_container_width=True)


def _handle_upload(uploaded_file):
    filename = uploaded_file.name
    dest_path = os.path.join("data", filename)
    file_bytes = uploaded_file.read()

    with st.sidebar:
        with st.spinner(f"Indexing **{filename}**…"):
            os.makedirs("data", exist_ok=True)
            with open(dest_path, "wb") as f:
                f.write(file_bytes)
            try:
                num_chunks = ingest_single_document(dest_path, filename)
                st.success(f"✅ **{filename}** indexed! ({num_chunks} chunks)", icon="✨")
                # Bust the documentInfo cache so new doc appears in sidebar
                get_retriever.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Indexing failed: {e}")
                # Remove the saved file if indexing failed
                if os.path.exists(dest_path):
                    os.remove(dest_path)


# ── Document result card ──────────────────────────────────────────────────────
def render_result_card(doc_info: dict, snippet: str, index: int):
    meta = get_doc_meta(doc_info.get("source", ""))
    keywords = meta.get("keywords", [])
    tag = meta.get("classification", "")
    score = doc_info.get("relevance_score", 0.0)
    source = doc_info.get("source", "Unknown")

    # Location info
    if "row" in doc_info:
        location = f"Row {doc_info['row']}"
    elif "page" in doc_info:
        location = f"Page {doc_info['page']}"
    else:
        location = ""

    doc_url = f"?page=details&doc={source}"
    pills_html = "".join(f'<span class="pill">{k}</span>' for k in keywords[:4])
    if tag:
        pills_html = f'<span class="pill">{tag}</span>' + pills_html

    bar_pct = int(min(score, 1.0) * 100)

    card = f"""
    <a href="{doc_url}" class="doc-card">
        <div class="doc-card-title">📄 {source} {f'— {location}' if location else ''}</div>
        <div class="doc-card-snippet">{snippet}</div>
        <div style="margin: 0.4rem 0;">{pills_html}</div>
        <div class="relevance-bar-wrap">
            <div class="relevance-label">Relevance: {relevance_badge(score)} ({score:.0%})</div>
            <div class="relevance-bar-bg">
                <div class="relevance-bar-fill" style="width:{bar_pct}%;"></div>
            </div>
        </div>
    </a>
    """
    st.markdown(card, unsafe_allow_html=True)


# ── Document detail view ──────────────────────────────────────────────────────
def render_document_details(doc_name: str):
    full_path = os.path.join("data", doc_name)
    col_doc, col_chat = st.columns([3, 2], gap="large")

    with col_doc:
        st.markdown(f'<p class="section-header">📄 {doc_name}</p>', unsafe_allow_html=True)
        meta = get_doc_meta(doc_name)
        keywords = ", ".join(meta.get("keywords", []))
        tag = meta.get("classification", "")

        if tag or keywords:
            info_md = ""
            if tag:
                info_md += f'<span class="pill">{tag}</span> '
            if keywords:
                info_md += f"&nbsp;&nbsp;**Keywords:** {keywords}"
            st.markdown(info_md, unsafe_allow_html=True)

        st.markdown("---")

        if doc_name.endswith(".csv"):
            try:
                df = read_csv_document(full_path)
                st.dataframe(df, use_container_width=True, height=540)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
        elif doc_name.endswith(".pdf"):
            try:
                text = read_pdf_document(full_path)
                st.markdown(
                    f"<div style='height:540px;overflow-y:auto;background:#0F0F1A;border:1px solid #312E81;"
                    f"border-radius:12px;padding:1rem;font-size:0.88em;color:#CBD5E1;line-height:1.7;'>"
                    f"{text}</div>",
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"Could not read PDF: {e}")
        else:
            st.error("Unsupported file format.")

    with col_chat:
        st.markdown('<p class="section-header">💬 Chat with this Document</p>', unsafe_allow_html=True)
        _render_chat_panel(doc_name)


def _render_chat_panel(doc_name: str):
    init_chat()

    # Initialise the chain for this document if not already done
    if st.session_state.qa_chain is None:
        with st.spinner("Loading document into memory…"):
            try:
                st.session_state.qa_chain = DocumentQAChain(retriever, doc_name)
            except Exception as e:
                st.error(f"Could not load document chain: {e}")
                return

    render_chat()

    user_msg = st.chat_input("Ask something about this document…")
    if user_msg and user_msg.strip():
        send_message(user_msg.strip(), st.session_state.qa_chain)
        st.rerun()


# ── Main search page ──────────────────────────────────────────────────────────
def render_search_page():
    # Hero
    st.markdown(
        '<div class="lumina-hero">'
        '<h1 class="lumina-title">✨ Lumina</h1>'
        '<p class="lumina-tagline">Illuminate your documents with AI — search, explore, and chat.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    # Search bar (centred-ish)
    _, col, _ = st.columns([1, 4, 1])
    with col:
        query = st.text_input(
            "Search documents",
            placeholder="Search across all your documents…",
            key="global_search",
            label_visibility="collapsed",
        )

    if not query:
        # Empty state
        docs = get_document_list()
        if not docs:
            st.markdown(
                "<div style='text-align:center;color:#475569;margin-top:3rem;'>"
                "<p style='font-size:2em;'>📂</p>"
                "<p>No documents yet.</p>"
                "<p>Upload a <strong>PDF or CSV</strong> from the sidebar to get started.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
        return

    with st.spinner("Searching…"):
        results = invoke_retriever(query)

    if not results:
        st.info("No relevant results found. Try rephrasing your query.")
        return

    # Deduplicate
    seen_content: set[str] = set()
    unique_results = []
    for doc in results:
        if doc.page_content not in seen_content:
            seen_content.add(doc.page_content)
            unique_results.append(doc)

    st.markdown(
        f'<p class="section-header">🔍 {len(unique_results)} Relevant Result{"s" if len(unique_results) != 1 else ""}</p>',
        unsafe_allow_html=True,
    )

    for i, doc in enumerate(unique_results):
        render_result_card(doc.metadata, doc.page_content, i)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    render_sidebar()

    params = st.query_params
    if (
        params.get("page") == "details"
        and "doc" in params
        and params.get("doc")
    ):
        # Reset chat state when switching documents
        doc_param = params["doc"]
        if st.session_state.get("_current_doc") != doc_param:
            st.session_state["_current_doc"] = doc_param
            st.session_state.pop("chat_history", None)
            st.session_state.pop("qa_chain", None)
        render_document_details(doc_param)
    else:
        render_search_page()


if __name__ == "__main__":
    main()
