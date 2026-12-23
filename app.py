"""
Simple Streamlit web interface for the Payment Policy RAG Assistant.

Run locally with:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    API_KEY_PLACEHOLDER,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DOCS_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_TOP_K,
    answer_question,
    build_index,
    load_documents,
    load_embedder,
)

load_dotenv(override=False)

st.set_page_config(
    page_title="Payment Policy RAG Assistant",
    page_icon=":material/policy:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embedder(model_name: str):
    return load_embedder(model_name)


@st.cache_resource(show_spinner="Building FAISS search index...")
def get_index(docs_dir: str, chunk_size: int, chunk_overlap: int, embedding_model: str):
    embedder = get_embedder(embedding_model)
    return build_index(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        embedder=embedder,
    )


def has_configured_api_key() -> bool:
    load_dotenv(override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key and key != API_KEY_PLACEHOLDER)


# --- Sidebar controls ---
with st.sidebar:
    st.header("Settings")

    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=200,
        max_value=1500,
        value=DEFAULT_CHUNK_SIZE,
        step=50,
        help="Larger chunks keep more surrounding context; smaller chunks give tighter matches.",
    )
    max_overlap = max(0, chunk_size - 50)
    default_overlap = min(DEFAULT_CHUNK_OVERLAP, max_overlap)
    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=min(400, max_overlap),
        value=default_overlap,
        step=20,
        help="Shared characters between neighboring chunks so rules are not split abruptly.",
    )
    top_k = st.slider(
        "Passages to retrieve (top-k)",
        min_value=1,
        max_value=5,
        value=DEFAULT_TOP_K,
    )
    min_score = st.slider(
        "Minimum similarity score",
        min_value=0.0,
        max_value=0.8,
        value=0.0,
        step=0.05,
        help="0.0 disables the cutoff and lets the LLM decide. Higher values return 'not found' automatically.",
    )

    st.divider()
    st.subheader("Models")
    st.caption(f"LLM: `{DEFAULT_GROQ_MODEL}` (Groq)")
    st.caption(f"Embeddings: `{DEFAULT_EMBEDDING_MODEL}`")

    key_ready = has_configured_api_key()
    if key_ready:
        st.success("API key loaded from `.env`.", title="Groq API key ready")
    else:
        st.warning(
            "Open `.env` and replace `paste_your_groq_api_key_here` with your free Groq key.",
            title="Groq API key missing",
        )

    st.divider()
    st.subheader("Loaded policy files")
    try:
        loaded_docs = load_documents(DEFAULT_DOCS_DIR)
        for doc in loaded_docs:
            if doc.source_url:
                st.markdown(f"- [{doc.source_file}]({doc.source_url})")
            else:
                st.markdown(f"- `{doc.source_file}`")
    except FileNotFoundError as exc:
        st.error(str(exc), title="Documents folder error")


# --- Main UI ---
st.title("Payment policy RAG assistant")
st.caption(
    "Answers refund, dispute, and buyer protection questions using only the policy text files in `docs/`. "
    "Every answer cites its source passage, or replies `not found`."
)

if not has_configured_api_key():
    st.info(
        "You can test document search right now using **Retrieve passages only** below. "
        "To generate full answers, paste your free Groq API key into `.env` (see `README.md`).",
        title="Setup tip",
    )

with st.form("question_form"):
    question = st.text_area(
        "Ask a question about payment policies",
        placeholder="Example: How long does a Stripe refund usually take to appear on a customer's statement?",
        height=100,
    )
    with st.container(horizontal=True):
        ask_clicked = st.form_submit_button(
            "Ask assistant",
            type="primary",
            icon=":material/search:",
        )
        retrieve_clicked = st.form_submit_button(
            "Retrieve passages only",
            icon=":material/manage_search:",
        )

st.caption(
    "Try asking: *How long do Stripe refunds take to appear?* · "
    "*When does eBay Money Back Guarantee cover an item not received?* · "
    "*What is the refund policy on Mars?* (should reply `not found`)"
)

if ask_clicked or retrieve_clicked:
    clean_q = question.strip()
    if not clean_q:
        st.warning("Please type a question first.", title="Empty question")
        st.stop()

    try:
        rag_index = get_index(
            docs_dir=DEFAULT_DOCS_DIR,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=DEFAULT_EMBEDDING_MODEL,
        )
    except Exception as exc:
        st.error(str(exc), title="Failed to build search index")
        st.stop()

    if retrieve_clicked:
        retrieved, ret_latency = rag_index.retrieve(clean_q, top_k=top_k)
        st.subheader("Retrieved passages (search only)")
        st.caption(
            f"Searched {len(rag_index.chunks)} chunks across {len(rag_index.docs)} files "
            f"in {ret_latency:.3f}s."
        )
        for item in retrieved:
            with st.container(border=True):
                header = f"**Passage {item.rank}** — `{item.chunk.source_file}` (similarity score: `{item.score:.3f}`)"
                st.markdown(header)
                if item.chunk.source_url:
                    st.caption(f"Source: {item.chunk.source_url}")
                st.text(item.chunk.text)
    else:
        with st.spinner("Searching policies and generating cited answer..."):
            try:
                load_dotenv(override=True)
                api_key = os.getenv("GROQ_API_KEY", "").strip()
                response = answer_question(
                    rag_index=rag_index,
                    question=clean_q,
                    top_k=top_k,
                    model=DEFAULT_GROQ_MODEL,
                    api_key=api_key,
                    min_score=min_score,
                )
            except Exception as exc:
                st.error(str(exc), title="Could not generate answer")
                st.stop()

        st.subheader("Answer")
        if response.is_not_found:
            st.info(
                "not found — the saved policy documents do not contain enough information to answer this question.",
                title="Not found in policy documents",
            )
        else:
            with st.container(border=True):
                st.markdown(response.answer)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Retrieval time", f"{response.retrieval_latency_s:.3f} s")
        col2.metric("LLM time", f"{response.llm_latency_s:.2f} s")
        col3.metric("Total time", f"{response.total_latency_s:.2f} s")
        col4.metric("Total tokens", f"{response.total_tokens}")

        st.subheader("Source passages retrieved")
        for item in response.retrieved:
            with st.container(border=True):
                st.markdown(
                    f"**Passage {item.rank}** — `{item.chunk.source_file}` "
                    f"(similarity score: `{item.score:.3f}`)"
                )
                if item.chunk.source_url:
                    st.caption(f"Source: {item.chunk.source_url}")
                st.text(item.chunk.text)

st.divider()
st.caption(
    f"Policy snapshot location: `{Path(DEFAULT_DOCS_DIR).resolve().name}/` · "
    "All answers should be verified against the cited official source URL."
)
