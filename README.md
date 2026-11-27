# RAG-based Study Assistant Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your uploaded ECE notes and PDFs. Answers are grounded in the retrieved content, with source file and page citations.

## Tech Stack
Python, LangChain, Hugging Face Embeddings (all-MiniLM-L6-v2), FAISS, Groq LLM API, Streamlit

## How it works
```
Upload PDF/TXT -> Load text -> Split into chunks -> Embed (HF MiniLM) -> Store in FAISS
Question -> Embed -> Top-k similarity search -> Prompt (rules + context + question) -> LLM -> Answer + sources
```

## Project Structure
```
app.py              Streamlit UI
config.py           Settings (chunk size, model, top-k)
requirements.txt
.env.example        Copy to .env and add your key
data/               Uploaded files
faiss_index/        Saved vector database
src/
  ingest.py         Load + chunk documents
  vectorstore.py    Embeddings + FAISS
  rag_chain.py      Prompt + LLM + answer generation
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac/Linux

pip install -r requirements.txt

copy .env.example .env           # Mac/Linux: cp .env.example .env
# edit .env and add your free key from https://console.groq.com

streamlit run app.py
```

Upload your PDFs in the sidebar, click **Process documents**, then ask questions.

## Key Features
- Semantic search over your own notes using FAISS
- Prompt engineering to limit hallucination (context-only answers, fixed fallback reply, low temperature)
- Source citations with file name and page number
- Persistent vector index across sessions
- Supports PDF, TXT and MD files

## Configuration
Edit `config.py` to change chunk size, overlap, top-k, embedding model or LLM.

## Future Improvements
Chat memory, MMR retrieval, OCR for scanned PDFs, hybrid search with reranking.
