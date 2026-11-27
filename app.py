import os
import streamlit as st

from config import DATA_DIR, GROQ_API_KEY
from src.ingest import ingest_file
from src.vectorstore import build_or_update_index, load_index
from src.rag_chain import answer_question

st.set_page_config(page_title="ECE Study Assistant", page_icon="📘", layout="wide")
st.title("📘 ECE Study Assistant (RAG Chatbot)")
st.caption("Ask questions from your own notes and PDFs. Answers come only from your documents.")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Add it to your .env file and restart.")
    st.stop()

os.makedirs(DATA_DIR, exist_ok=True)

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_index()

# ---------- Sidebar: upload & index ----------
with st.sidebar:
    st.header("📂 Upload Notes")
    files = st.file_uploader(
        "PDF or TXT files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.button("Process documents", use_container_width=True) and files:
        with st.spinner("Reading, chunking and embedding..."):
            total_chunks = 0
            for f in files:
                save_path = os.path.join(DATA_DIR, f.name)
                with open(save_path, "wb") as out:
                    out.write(f.getbuffer())
                chunks = ingest_file(save_path)
                st.session_state.vectorstore = build_or_update_index(chunks)
                total_chunks += len(chunks)
        st.success(f"Indexed {len(files)} file(s) → {total_chunks} chunks.")

    if st.session_state.vectorstore is None:
        st.info("No index yet. Upload and process a document to begin.")
    else:
        st.success("Knowledge base ready ✅")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📑 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['file']} (page {s['page']})**")
                    st.caption(s["text"])

# ---------- Chat input ----------
question = st.chat_input("Ask a question from your notes...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            reply = "Please upload and process your notes first."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            with st.spinner("Searching your notes..."):
                answer, docs = answer_question(st.session_state.vectorstore, question)
            st.markdown(answer)

            sources = [
                {
                    "file": d.metadata.get("source", "unknown"),
                    "page": d.metadata.get("page", "-"),
                    "text": d.page_content[:300] + "...",
                }
                for d in docs
            ]
            with st.expander("📑 Sources"):
                for s in sources:
                    st.markdown(f"**{s['file']} (page {s['page']})**")
                    st.caption(s["text"])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
