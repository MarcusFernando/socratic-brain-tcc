"""
Exports públicos do módulo de Indexação
"""

from src.indexing.models import DocumentChunk
from src.indexing.chunker import BaseChunker, MarkdownChunker
from src.indexing.vector_store import (
    ChromaVectorStore,
    LocalEmbeddingFunction,
    GeminiEmbeddingFunction,
    get_default_embedding_function,
)
from src.indexing.pipeline import IndexingPipeline

__all__ = [
    "DocumentChunk",
    "BaseChunker",
    "MarkdownChunker",
    "ChromaVectorStore",
    "LocalEmbeddingFunction",
    "GeminiEmbeddingFunction",
    "get_default_embedding_function",
    "IndexingPipeline",
]
