import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
INDEX_DIR = "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.1   # low = more factual
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
