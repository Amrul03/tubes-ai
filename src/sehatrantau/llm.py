"""Akses LLM, embedding, dan retriever. Semua dimuat lazy agar graf bisa
di-import (mis. oleh LangGraph Studio) walau model/vector store belum ada."""
import os
from functools import lru_cache

from sehatrantau import settings  # noqa: F401  (memuat .env)
from sehatrantau.settings import VECTORSTORE_DIR


@lru_cache
def get_llm():
    """LLM dengan routing multi API key + fallback antar-provider (lihat llm_router.py).
    Dipakai agen seperti chat model biasa: .invoke(...) dan .with_structured_output(...).invoke(...)."""
    from sehatrantau.llm_router import LLMRouter
    return LLMRouter()


class _E5Embeddings:
    """Pembungkus multilingual-e5: model ini butuh awalan 'query: ' / 'passage: '."""

    def __init__(self, base):
        self.base = base

    def embed_documents(self, texts):
        return self.base.embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return self.base.embed_query(f"query: {text}")


@lru_cache
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    name = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
    base = HuggingFaceEmbeddings(model_name=name, encode_kwargs={"normalize_embeddings": True})
    return _E5Embeddings(base) if "e5" in name.lower() else base


@lru_cache
def get_vectorstore(nama: str):
    from langchain_chroma import Chroma
    return Chroma(collection_name=nama, embedding_function=get_embeddings(),
                  persist_directory=str(VECTORSTORE_DIR))


def get_retriever(nama: str, k: int = 4):
    """nama: 'ppk' (Panduan Praktik Klinis FKTP) atau 'obat' (Pedoman Obat Bebas)."""
    return get_vectorstore(nama).as_retriever(search_kwargs={"k": k})
