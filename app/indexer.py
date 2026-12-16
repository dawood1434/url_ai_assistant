import uuid
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(model_name=settings.embedding_model)

def _split(docs):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=settings.chunk_tokens, chunk_overlap=settings.chunk_overlap
    )
    return splitter.split_documents(docs)


def build_index(docs):
    return Chroma.from_documents(
        _split(docs), get_embeddings(), collection_name=f"c{uuid.uuid4().hex}",
        collection_metadata={"hnsw:space": "cosine"},   # distance = 1 - cosine similarity
    )


def add_pages(store, docs):
    store.add_documents(_split(docs))