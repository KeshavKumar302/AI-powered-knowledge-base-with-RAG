from pathlib import Path

import streamlit as st

from rag import ask, ingest_pdfs

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="AI Knowledge Base", page_icon="📚")
st.title("📚 AI Knowledge Base")
st.caption("Ask questions about your PDFs. Answers are grounded in the documents, with sources.")

# ---- Sidebar: upload + ingest ----
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Ingest uploaded PDFs", disabled=not uploads):
        paths = []
        for f in uploads:
            p = DATA_DIR / f.name
            p.write_bytes(f.getbuffer())
            paths.append(p)
        with st.spinner("Reading, chunking and embedding..."):
            n = ingest_pdfs(paths)
        st.success(f"Added {n} chunks from {len(paths)} file(s).")
    st.markdown("**In ./data:**")
    for p in sorted(DATA_DIR.glob("*.pdf")):
        st.write(f"• {p.name}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---- Chat ----
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['id']}] {s['file']}, page {s['page']}**")
            st.caption(s["snippet"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input("Ask a question about your documents..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = ask(question, history=history)
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
