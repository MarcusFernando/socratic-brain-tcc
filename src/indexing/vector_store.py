"""
Módulo de Banco Vetorial — Camada de Indexação
==============================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este módulo implementa a persistência vetorial com o ChromaDB.
    A arquitetura adota o princípio de Dependency Inversion (SOLID: D):
    
    - O banco `ChromaVectorStore` recebe uma `EmbeddingFunction` abstrata do Chroma.
    - Implementamos dois Embedding Providers que herdam de `chromadb.EmbeddingFunction`:
      1. `GeminiEmbeddingFunction`: Provedor principal via API do Gemini.
      2. `LocalEmbeddingFunction`: Plano B local com `sentence-transformers/all-MiniLM-L6-v2`.
    
    Segurança e Robustez:
    - O método `get_default_embedding_function` detecta dinamicamente a presença
      da chave `GEMINI_API_KEY` e inicializa o Gemini. Se a chave não for encontrada
      ou falhar, ele ativa graciosamente o SentenceTransformers local (Fail-Closed).
"""

from __future__ import annotations

import os
from pathlib import Path
import chromadb
from loguru import logger

from src.indexing.models import DocumentChunk


class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Provedor de Embeddings 100% Local (SentenceTransformers).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        logger.info(
            "LocalEmbeddingFunction preparada | modelo='{}'",
            self.model_name
        )

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        # Carregamento preguiçoso (Lazy Loading) do modelo para economizar RAM
        # se o banco não for chamado.
        if self._model is None:
            logger.info(
                "Carregando SentenceTransformer localmente (all-MiniLM-L6-v2)..."
            )
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

        embeddings = self._model.encode(input)
        return [e.tolist() for e in embeddings]


class GeminiEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Provedor de Embeddings via API do Google Gemini.
    """

    def __init__(
        self,
        model_name: str = "models/text-embedding-004",
        api_key: str | None = None
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._configured = False

        if self.api_key:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._configured = True
            logger.info(
                "GeminiEmbeddingFunction configurada com API Key externa | modelo='{}'",
                self.model_name
            )

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        if not self._configured:
            # Busca de última hora se a chave de ambiente foi injetada tardiamente
            self.api_key = os.environ.get("GEMINI_API_KEY")
            if not self.api_key:
                logger.error("GEMINI_API_KEY não encontrada nas variáveis de ambiente.")
                raise ValueError(
                    "GEMINI_API_KEY não configurada. Defina a variável de ambiente."
                )
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._configured = True

        import google.generativeai as genai
        logger.debug(
            "Solicitando {} embeddings para o Gemini API...",
            len(input)
        )
        response = genai.embed_content(model=self.model_name, content=input)
        
        # A API retorna a chave 'embedding' como uma lista de vetores
        return response["embedding"]


def get_default_embedding_function() -> chromadb.EmbeddingFunction:
    """
    Fábrica inteligente de Embedding Functions com comportamento de Fallback.
    
    Se GEMINI_API_KEY estiver configurada -> Usa Gemini.
    Caso ocorra qualquer erro ou a chave não exista -> Usa SentenceTransformers local (Plano B).
    """
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        try:
            return GeminiEmbeddingFunction(api_key=gemini_key)
        except Exception as err:
            logger.warning(
                "Falha ao carregar o provedor Gemini: {}."
                "Ativando fallback local.",
                str(err)
            )

    logger.info("Ativando modelo local SentenceTransformers (all-MiniLM-L6-v2).")
    return LocalEmbeddingFunction()


class ChromaVectorStore:
    """
    Wrapper de abstração do ChromaDB local.
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "socratic_knowledge",
        embedding_function: chromadb.EmbeddingFunction | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Inicializa cliente de banco de dados persistente em disco
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        
        # Se não fornecido, obtém o provedor padrão (com lógica de fallback)
        self._embedding_function = embedding_function or get_default_embedding_function()

        # Cria ou recupera a coleção vetorial
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_function,
        )

        logger.info(
            "ChromaVectorStore pronto | persist_dir='{}' | "
            "coleção='{}' | embeddings={}",
            self.persist_dir,
            collection_name,
            type(self._embedding_function).__name__,
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """
        Insere uma lista de DocumentChunks na coleção do ChromaDB.
        """
        if not chunks:
            logger.debug("Nenhum chunk enviado para inserção no ChromaDB.")
            return

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for chunk in chunks:
            cid, text, metadata = chunk.to_chroma_format()
            ids.append(cid)
            documents.append(text)
            metadatas.append(metadata)

        logger.info(
            "Indexando {} chunks na coleção '{}'...",
            len(chunks),
            self._collection.name
        )
        
        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("✅ Indexação concluída com sucesso no ChromaDB.")

    def similarity_search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Pesquisa chunks semanticamente similares à query informada.
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
        )

        formatted_results = []
        if results and "ids" in results and results["ids"]:
            ids = results["ids"][0]
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = (
                results["distances"][0]
                if "distances" in results
                else [0.0] * len(ids)
            )

            for i in range(len(ids)):
                formatted_results.append({
                    "id": ids[i],
                    "content": documents[i],
                    "metadata": metadatas[i],
                    "distance": distances[i],
                })

        return formatted_results

    def reset_collection(self) -> None:
        """
        Limpa todos os registros da coleção (útil para testes e re-indexação).
        """
        logger.warning(
            "⚠️ Limpando coleção '{}' do ChromaDB...",
            self._collection.name
        )
        # ChromaDB não aceita um filtro 'where' vazio.
        # Por isso, buscamos todas as chaves e deletamos caso existam registros.
        results = self._collection.get()
        if results and "ids" in results and results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info("Coleção redefinida com sucesso.")
        else:
            logger.info("A coleção já está vazia.")
