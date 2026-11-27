import os
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL, INDEX_DIR


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the embedding model once and reuse it."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def index_exists() -> bool:
    return os.path.exists(os.path.join(INDEX_DIR, "index.faiss"))


def build_or_update_index(chunks):
    """Create a new FAISS index or add chunks to the existing one."""
    embeddings = get_embeddings()

    if index_exists():
        vs = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
        vs.add_documents(chunks)
    else:
        vs = FAISS.from_documents(chunks, embeddings)

    os.makedirs(INDEX_DIR, exist_ok=True)
    vs.save_local(INDEX_DIR)
    return vs


def load_index():
    """Load the saved FAISS index, or return None if it does not exist."""
    if not index_exists():
        return None
    return FAISS.load_local(
        INDEX_DIR, get_embeddings(), allow_dangerous_deserialization=True
    )
