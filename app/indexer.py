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


def build_index(doc: Document) -> Chroma:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=settings.chunk_tokens, chunk_overlap=settings.chunk_overlap
    )
    chunks = splitter.split_documents([doc])
    return Chroma.from_documents(
        chunks, get_embeddings(), collection_name=f"c{uuid.uuid4().hex}"
    )