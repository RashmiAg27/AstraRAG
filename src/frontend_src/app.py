import sys
import os
# Add project root to sys.path BEFORE any imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import time

import streamlit as st
import requests
from src.frontend_src.config.frontend_settings import Settings

settings = Settings()

st.set_page_config(
    page_title="AstraRAG",
    page_icon="🤖",
    layout="centered",
)
st.title("💬 AstraRAG - Agentic RAG Chatbot")

with st.sidebar:
    st.header("Upload a document")
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "docx", "html", "htm"])
    if uploaded_file is not None and st.button("Upload & Ingest"):
        with st.spinner("Uploading..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                resp = requests.post(settings.UPLOAD_ENDPOINT_URL, files=files)
                resp.raise_for_status()
                file_name = resp.json().get("file_name")
            except Exception as e:
                st.error(f"Upload failed: {e}")
                file_name = None

        if file_name:
            with st.spinner(f"Ingesting {file_name}..."):
                while requests.get(settings.STATUS_ENDPOINT_URL).json().get("ingesting", False):
                    time.sleep(1)
            st.success(f"Ingested: {file_name}")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def render_citations(citations):
    if not citations:
        return
    st.markdown("**Sources:**")
    for c in citations:
        label = c.get("file_name", "unknown")
        if c.get("page_label"):
            label += f" (p. {c['page_label']})"
        url = c.get("url")
        if url:
            st.markdown(f"- [{label}]({url})")
        else:
            st.markdown(f"- {label}")
        if c.get("snippet"):
            st.caption(c["snippet"])


for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("role") == "assistant":
            citations = message.get("citations", [])
            tool_used = message.get("tool_used")
            rationale = message.get("rationale")
            render_citations(citations)
            if tool_used or rationale:
                with st.expander("Show details (tool & rationale)"):
                    st.markdown(f"**Tool Used:** {tool_used if tool_used else 'N/A'}")
                    st.markdown(f"**Rationale:** {rationale if rationale else 'N/A'}")

user_prompt = st.chat_input("Ask Chatbot...", disabled=st.session_state.pending_prompt is not None)

if user_prompt:
    st.session_state.chat_history.append({"role": "user", "content": user_prompt})
    st.session_state.pending_prompt = user_prompt
    st.rerun()

if st.session_state.pending_prompt is not None:
    payload = {"chat_history": st.session_state.chat_history}
    with st.spinner("Thinking..."):
        try:
            response = requests.post(settings.CHAT_ENDPOINT_URL, json=payload)
            response.raise_for_status()
            response_json = response.json()
            assistant_response = response_json.get("answer", "(No response)")
            tool_used = response_json.get("tool_used", "N/A")
            rationale = response_json.get("rationale", "N/A")
            citations = response_json.get("citations", [])
        except Exception as e:
            assistant_response = f"Error: {e}"
            tool_used = "N/A"
            rationale = "N/A"
            citations = []

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": assistant_response,
        "tool_used": tool_used,
        "rationale": rationale,
        "citations": citations
    })
    st.session_state.pending_prompt = None
    st.rerun()