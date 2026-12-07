"""Streamlit demo UI for the RAG Platform.

Communicates exclusively with the HTTP API via ``ui.client.RagApiClient``.
Imports nothing from ``rag`` internals.
"""

from __future__ import annotations

import os
import time
from typing import Any

import streamlit as st

from ui.client import ApiError, CitationItem, RagApiClient, StageTraceItem

DEFAULT_API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000")
DEFAULT_API_KEY = os.environ.get("RAG_API_KEY") or os.environ.get("API_KEY", "dev-secret-key")
SUPPORTED_UPLOAD_TYPES = ["pdf", "docx", "html", "htm", "md", "markdown", "txt"]


def _format_api_error(exc: ApiError) -> str:
    req = f" (request_id={exc.request_id})" if exc.request_id else ""
    return f"[{exc.code}] {exc.message}{req}"


def _render_sidebar(
    base_url: str, api_key: str
) -> tuple[RagApiClient, int, list[str] | None, bool]:
    """Render sidebar connection, retrieval, and document-filter controls."""
    st.sidebar.header("Connection")
    configured_url = st.sidebar.text_input("API URL", value=base_url)
    configured_key = st.sidebar.text_input("API Key", value=api_key, type="password")
    client = RagApiClient(base_url=configured_url, api_key=configured_key)

    try:
        health = client.health()
        st.sidebar.success(f"API {health.status} (v{health.version})")
    except ApiError as exc:
        st.sidebar.error(f"API unreachable: {exc.message}")

    st.sidebar.header("Retrieval Options")
    k = int(st.sidebar.slider("Top-K chunks (k)", min_value=1, max_value=20, value=5))
    stream_enabled = st.sidebar.checkbox("Stream response (SSE)", value=True)

    selected_doc_ids: list[str] | None = None
    try:
        docs_result = client.list_documents(limit=100, offset=0, status="ready")
        options = {f"{doc.filename} ({doc.id[:8]})": doc.id for doc in docs_result.items}
        selected_labels = st.sidebar.multiselect(
            "Filter by documents",
            options=list(options.keys()),
            help="Leave empty to search across all ready documents.",
        )
        if selected_labels:
            selected_doc_ids = [options[label] for label in selected_labels]
    except ApiError as exc:
        st.sidebar.warning(f"Document filter unavailable: {_format_api_error(exc)}")

    return client, k, selected_doc_ids, stream_enabled


def _poll_upload_job(
    client: RagApiClient,
    filename: str,
    job_id: str,
    timeout_s: float = 120.0,
) -> None:
    """Poll GET /v1/jobs/{id} and render progress until completion."""
    progress = st.progress(0.1, text=f"{filename}: queued...")
    status_box = st.empty()
    deadline = time.monotonic() + timeout_s

    while time.monotonic() < deadline:
        try:
            job = client.get_job(job_id)
        except ApiError as exc:
            if exc.status_code == 404:
                time.sleep(0.25)
                continue
            progress.empty()
            status_box.error(f"{filename}: {_format_api_error(exc)}")
            return

        if job.status == "queued":
            progress.progress(0.25, text=f"{filename}: queued (job {job_id[:8]})")
        elif job.status == "running":
            progress.progress(0.65, text=f"{filename}: indexing chunks & embeddings...")
        elif job.status == "succeeded":
            progress.progress(1.0, text=f"{filename}: indexed")
            status_box.success(f"{filename}: ingestion succeeded (document {job.document_id})")
            return
        elif job.status == "failed":
            progress.empty()
            status_box.error(f"{filename}: ingestion failed — {job.error or 'unknown error'}")
            return

        time.sleep(0.5)

    progress.empty()
    status_box.error(f"{filename}: timed out waiting for job {job_id}")


def _render_upload_page(client: RagApiClient) -> None:
    """Render multi-file upload and job polling view."""
    st.header("Upload Documents")
    files = st.file_uploader(
        "Select one or more documents to ingest",
        type=SUPPORTED_UPLOAD_TYPES,
        accept_multiple_files=True,
    )

    if st.button("Upload & Index", type="primary", disabled=not files):
        for uploaded in files or []:
            content_type = uploaded.type or "application/octet-stream"
            try:
                result = client.upload_document(
                    filename=uploaded.name,
                    content=uploaded.getvalue(),
                    content_type=content_type,
                )
            except ApiError as exc:
                st.error(f"{uploaded.name}: {_format_api_error(exc)}")
                continue

            if result.duplicate:
                st.info(
                    f"{uploaded.name}: duplicate content already ingested "
                    f"(document `{result.document_id}`)."
                )
            elif result.job_id is not None:
                _poll_upload_job(client, uploaded.name, result.job_id)
            else:
                st.warning(f"{uploaded.name}: upload accepted without a job ID.")


def _render_documents_page(client: RagApiClient) -> None:
    """Render document inventory table with status filter and delete controls."""
    st.header("Documents")
    col1, col2 = st.columns([2, 1])
    with col1:
        status_choice = st.selectbox(
            "Status filter",
            options=["all", "ready", "processing", "pending", "failed"],
            index=0,
        )
    with col2:
        page_size = int(st.number_input("Page size", min_value=5, max_value=100, value=20, step=5))

    status_filter = None if status_choice == "all" else status_choice
    page = int(st.session_state.get("docs_page", 0))

    try:
        listing = client.list_documents(
            limit=page_size,
            offset=page * page_size,
            status=status_filter,
        )
    except ApiError as exc:
        st.error(f"Failed to load documents: {_format_api_error(exc)}")
        return

    st.caption(f"Showing {len(listing.items)} of {listing.total} documents")
    if not listing.items:
        st.info("No documents match the selected filter.")
        return

    table_rows = [
        {
            "Filename": doc.filename,
            "Status": doc.status,
            "Document ID": doc.id,
            "Created": doc.created_at,
        }
        for doc in listing.items
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.subheader("Manage Documents")
    for doc in listing.items:
        row_col1, row_col2, row_col3, row_col4 = st.columns([3, 1.5, 2.5, 1])
        row_col1.write(f"**{doc.filename}**")
        row_col2.write(f"`{doc.status}`")
        row_col3.caption(doc.id)
        if row_col4.button("Delete", key=f"delete_doc_{doc.id}"):
            try:
                client.delete_document(doc.id)
                st.success(f"Deleted {doc.filename}")
                st.rerun()
            except ApiError as exc:
                st.error(f"Delete failed: {_format_api_error(exc)}")

    nav_prev, nav_next = st.columns(2)
    with nav_prev:
        if st.button("Previous page", disabled=page == 0):
            st.session_state["docs_page"] = max(0, page - 1)
            st.rerun()
    with nav_next:
        has_more = (page + 1) * page_size < listing.total
        if st.button("Next page", disabled=not has_more):
            st.session_state["docs_page"] = page + 1
            st.rerun()


def _render_citations(citations: list[CitationItem], message_idx: int) -> None:
    """Render numbered citations and an interactive citation inspector."""
    if not citations:
        return

    st.markdown("**Citations**")
    labels: list[str] = []
    for citation in citations:
        loc_parts: list[str] = []
        if citation.page is not None:
            loc_parts.append(f"p. {citation.page}")
        if citation.section:
            loc_parts.append(citation.section)
        loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
        label = f"[{citation.index}] {citation.document_name}{loc}"
        labels.append(label)
        st.caption(label)

    selected_label = st.selectbox(
        "Inspect citation passage",
        options=labels,
        key=f"citation_select_{message_idx}",
    )
    selected_idx = labels.index(selected_label)
    chosen = citations[selected_idx]
    st.markdown(
        f"**Document:** `{chosen.document_name}` | "
        f"**Page:** `{chosen.page if chosen.page is not None else 'N/A'}` | "
        f"**Section:** `{chosen.section or 'N/A'}`"
    )
    st.info(chosen.text)


def _render_debug_trace(
    client: RagApiClient,
    message: dict[str, Any],
    message_idx: int,
    k: int,
    document_ids: list[str] | None,
) -> None:
    """Render per-stage latencies and retrieved chunks from pipeline trace."""
    trace: list[StageTraceItem] | None = message.get("trace")
    with st.expander("Debug trace"):
        if trace is None:
            st.caption(
                "Streaming SSE responses omit pipeline trace data. "
                "Click below to run a traced query and inspect stage latencies."
            )
            if st.button("Load pipeline trace", key=f"load_trace_{message_idx}"):
                try:
                    traced = client.query(
                        question=str(message["question"]),
                        k=k,
                        document_ids=document_ids,
                    )
                    message["trace"] = traced.trace
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Failed to fetch trace: {_format_api_error(exc)}")
            return

        if not trace:
            st.caption("No trace stages recorded.")
            return

        stage_rows = [
            {
                "Stage": stage.stage,
                "Latency (ms)": round(stage.latency_ms, 2),
                "Chunks": len(stage.results),
                "Invalid Citations": stage.invalid_citations,
            }
            for stage in trace
        ]
        st.dataframe(stage_rows, use_container_width=True, hide_index=True)

        for stage in trace:
            if stage.results:
                st.markdown(f"**{stage.stage} chunks**")
                chunk_rows = [
                    {"Chunk ID": chunk_id, "Score": round(score, 4)}
                    for chunk_id, score in stage.results
                ]
                st.dataframe(chunk_rows, use_container_width=True, hide_index=True)


def _render_feedback(client: RagApiClient, message: dict[str, Any], message_idx: int) -> None:
    """Render thumbs up/down feedback controls for an assistant answer."""
    query_log_id: str | None = message.get("query_log_id")
    if not query_log_id:
        return

    existing_feedback: str | None = message.get("feedback")
    if existing_feedback:
        st.caption(f"Feedback recorded: `{existing_feedback}`")
        return

    col_up, col_down, _ = st.columns([1, 1, 6])
    with col_up:
        if st.button("👍", key=f"fb_up_{message_idx}"):
            try:
                client.submit_feedback(query_log_id, "up")
                message["feedback"] = "up"
                st.rerun()
            except ApiError as exc:
                st.error(f"Feedback failed: {_format_api_error(exc)}")
    with col_down:
        if st.button("👎", key=f"fb_down_{message_idx}"):
            try:
                client.submit_feedback(query_log_id, "down")
                message["feedback"] = "down"
                st.rerun()
            except ApiError as exc:
                st.error(f"Feedback failed: {_format_api_error(exc)}")


def _render_chat_page(
    client: RagApiClient,
    k: int,
    document_ids: list[str] | None,
    stream_enabled: bool,
) -> None:
    """Render streaming chat Q&A page with citations, feedback, refusals, and trace."""
    st.header("Chat")
    messages: list[dict[str, Any]] = st.session_state.setdefault("chat_messages", [])

    for idx, msg in enumerate(messages):
        with st.chat_message("user"):
            st.write(msg["question"])
        with st.chat_message("assistant"):
            if msg.get("refused"):
                st.warning("Refused: insufficient grounded evidence in the selected documents.")
            st.write(msg["answer"])
            _render_citations(msg.get("citations") or [], idx)
            _render_feedback(client, msg, idx)
            _render_debug_trace(client, msg, idx, k, document_ids)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if not prompt:
        return

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        if stream_enabled:
            answer_placeholder = st.empty()
            tokens: list[str] = []
            citations: list[CitationItem] = []
            query_log_id: str | None = None
            stream_error: str | None = None

            try:
                for event in client.query_stream(prompt, k=k, document_ids=document_ids):
                    if event.kind == "token" and event.token is not None:
                        tokens.append(event.token)
                        answer_placeholder.markdown("".join(tokens) + "▌")
                    elif event.kind == "citations" and event.citations is not None:
                        citations = event.citations
                    elif event.kind == "done":
                        query_log_id = event.query_log_id
                    elif event.kind == "error":
                        stream_error = event.error_message or "Streaming request failed."
            except ApiError as exc:
                st.error(_format_api_error(exc))
                return

            if stream_error:
                st.error(stream_error)
                return

            full_answer = "".join(tokens)
            refused = len(citations) == 0
            if refused:
                answer_placeholder.empty()
                st.warning("Refused: insufficient grounded evidence in the selected documents.")
                st.write(full_answer)
            else:
                answer_placeholder.write(full_answer)

            entry: dict[str, Any] = {
                "question": prompt,
                "answer": full_answer,
                "refused": refused,
                "citations": citations,
                "query_log_id": query_log_id,
                "trace": None,
                "feedback": None,
            }
            messages.append(entry)
            msg_idx = len(messages) - 1
            _render_citations(citations, msg_idx)
            _render_feedback(client, entry, msg_idx)
            _render_debug_trace(client, entry, msg_idx, k, document_ids)
        else:
            try:
                res = client.query(prompt, k=k, document_ids=document_ids)
            except ApiError as exc:
                st.error(_format_api_error(exc))
                return

            if res.refused:
                st.warning("Refused: insufficient grounded evidence in the selected documents.")
            st.write(res.answer)
            entry = {
                "question": prompt,
                "answer": res.answer,
                "refused": res.refused,
                "citations": res.citations,
                "query_log_id": res.query_log_id,
                "trace": res.trace,
                "feedback": None,
            }
            messages.append(entry)
            msg_idx = len(messages) - 1
            _render_citations(res.citations, msg_idx)
            _render_feedback(client, entry, msg_idx)
            _render_debug_trace(client, entry, msg_idx, k, document_ids)


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="RAG Platform", page_icon="📚", layout="wide")
    st.title("RAG Document Intelligence")

    client, k, document_ids, stream_enabled = _render_sidebar(DEFAULT_API_URL, DEFAULT_API_KEY)
    page = st.sidebar.radio("Page", options=["Chat", "Upload", "Documents"], index=0)

    if page == "Chat":
        _render_chat_page(client, k=k, document_ids=document_ids, stream_enabled=stream_enabled)
    elif page == "Upload":
        _render_upload_page(client)
    else:
        _render_documents_page(client)


if __name__ == "__main__":
    main()
