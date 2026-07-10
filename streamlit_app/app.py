import streamlit as st
import requests

import os

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Document Q&A", layout="wide")

# ---------- Session state setup ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []  # list of {"question": ..., "answer": ..., "sources": [...]}

st.title("📄 RAG Document Q&A Assistant")

# ---------- Sidebar: upload + document list ----------
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF file(s)", type=["pdf"], accept_multiple_files=True
    )

    if uploaded_files and st.button("Upload"):
        for uploaded_file in uploaded_files:
            with st.spinner(f"Uploading {uploaded_file.name}..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/documents/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        timeout=60,
                    )
                    if response.status_code == 201:
                        data = response.json()
                        st.success(f"✅ {data['filename']} — {data['chunk_count']} chunks indexed")
                    else:
                        detail = response.json().get("detail", response.text)
                        st.error(f"❌ {uploaded_file.name}: {detail}")
                except requests.exceptions.RequestException as exc:
                    st.error(f"❌ Could not reach the API: {exc}")

    st.divider()
    st.header("Uploaded Documents")

    try:
        response = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        response.raise_for_status()
        documents = response.json()["documents"]
    except requests.exceptions.RequestException:
        st.error("Could not load document list. Is the API running?")
        documents = []

    if not documents:
        st.info("No documents uploaded yet.")
    else:
        for doc in documents:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{doc['filename']}**")
                st.caption(f"{doc['page_count']} pages · {doc['chunk_count']} chunks")
            with col2:
                if st.button("🗑️", key=f"delete_{doc['document_id']}"):
                    del_response = requests.delete(
                        f"{API_BASE_URL}/documents/{doc['document_id']}", timeout=10
                    )
                    if del_response.status_code == 200:
                        st.rerun()
                    else:
                        st.error("Failed to delete document.")

    # Optional document-scoping dropdown
    st.divider()
    doc_options = {"All documents": None}
    doc_options.update({doc["filename"]: doc["document_id"] for doc in documents})
    selected_doc_label = st.selectbox("Ask about:", list(doc_options.keys()))
    selected_document_id = doc_options[selected_doc_label]

    if st.button("🔄 New conversation"):
        st.session_state.session_id = None
        st.session_state.chat_log = []
        st.rerun()

# ---------- Main area: chat ----------
for exchange in st.session_state.chat_log:
    with st.chat_message("user"):
        st.write(exchange["question"])
    with st.chat_message("assistant"):
        st.write(exchange["answer"])
        if exchange["sources"]:
            with st.expander("Sources"):
                for src in exchange["sources"]:
                    st.write(f"📄 {src['document']} — page {src['page']}")

question = st.chat_input("Ask a question about your documents...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            payload = {"question": question}
            if st.session_state.session_id:
                payload["session_id"] = st.session_state.session_id
            if selected_document_id:
                payload["document_id"] = selected_document_id

            try:
                response = requests.post(f"{API_BASE_URL}/chat", json=payload, timeout=60)

                if response.status_code == 200:
                    data = response.json()
                    st.session_state.session_id = data["session_id"]
                    st.write(data["answer"])
                    if data["sources"]:
                        with st.expander("Sources"):
                            for src in data["sources"]:
                                st.write(f"📄 {src['document']} — page {src['page']}")

                    st.session_state.chat_log.append({
                        "question": question,
                        "answer": data["answer"],
                        "sources": data["sources"],
                    })
                elif response.status_code == 400:
                    st.warning(response.json().get("detail", "No documents uploaded yet."))
                elif response.status_code == 404:
                    st.error(response.json().get("detail", "Document not found."))
                elif response.status_code == 503:
                    st.error("The answer service is temporarily unavailable. Please try again.")
                else:
                    st.error(f"Unexpected error ({response.status_code}). Please try again.")

            except requests.exceptions.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")