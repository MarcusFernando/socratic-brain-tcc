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
import re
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
        model_name: str = "models/gemini-embedding-001",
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
                "GeminiEmbeddingFunction configurada | modelo='{}'",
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


def get_default_embedding_function(
    provider: str | None = None,
) -> chromadb.EmbeddingFunction:
    """
    Seleciona o provedor de embeddings de forma explícita e auditável.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        A escolha segue a variável de ambiente EMBEDDING_PROVIDER
        (ou o argumento `provider`), com os valores:
        - "local" (padrão): `all-MiniLM-L6-v2`, 100% offline e sem custo de cota.
          Foi o provedor usado na avaliação-piloto (Ragas), garantindo
          reprodutibilidade sem dependência de rede.
        - "gemini": `gemini-embedding-001` via API, com fallback automático para
          o local caso a `GEMINI_API_KEY` esteja ausente ou a inicialização falhe.

        IMPORTANTE: o mesmo provedor precisa ser usado na indexação e na consulta
        (dimensões vetoriais distintas são incompatíveis). Trocar de provedor
        exige reindexar o cofre.
    """
    provider = (provider or os.environ.get("EMBEDDING_PROVIDER", "local")).lower()

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                ef = GeminiEmbeddingFunction(api_key=api_key)
                logger.info("Provedor de embeddings selecionado: Gemini (primário).")
                return ef
            except Exception as exc:  # noqa: BLE001 — fail-safe para o fallback
                logger.warning(
                    "Falha ao inicializar embeddings Gemini ({}). "
                    "Ativando fallback local.", exc
                )
        else:
            logger.warning(
                "EMBEDDING_PROVIDER=gemini, mas GEMINI_API_KEY ausente. "
                "Ativando fallback local."
            )

    logger.info("Provedor de embeddings selecionado: Local (all-MiniLM-L6-v2).")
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

        # Cria ou recupera a coleção
        self._collection = self._client.get_or_create_collection(
            name="socratic_knowledge_local",
            embedding_function=self._embedding_function
        )

        # Cache do índice léxico BM25 (construído sob demanda na 1ª busca híbrida).
        self._bm25 = None
        self._bm25_child_ids: list[str] = []
        self._bm25_child_info: dict[str, tuple[str, dict]] = {}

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
        # Invalida o índice BM25 — será reconstruído na próxima busca.
        self._bm25 = None
        logger.info("✅ Indexação concluída com sucesso no ChromaDB.")

    def similarity_search(
        self, query: str, top_k: int = 5, expand_to_parent: bool = True
    ) -> list[dict]:
        """
        Recupera os chunks mais relevantes para a consulta.

        OBSERVAÇÃO DE AUDITORIA (TCC) — Busca Híbrida + Small-to-Big:
            Quando `expand_to_parent=True` (padrão), a recuperação combina duas
            estratégias sobre os fragmentos pequenos (`chunk_type='child'`):
            - busca densa (semântica) via embeddings no ChromaDB;
            - busca léxica (esparsa) via BM25 sobre o texto dos fragmentos.
            Os dois rankings são combinados por Reciprocal Rank Fusion (RRF), e
            cada acerto é então expandido para a janela ampla da seção-pai
            (`chunk_type='parent'`), entregue ao LLM. Se a coleção não contiver
            chunks hierárquicos (ex.: modo clássico/testes), o método recai
            graciosamente para a busca semântica direta.
        """
        if expand_to_parent:
            children = self._hybrid_child_search(query, pool=max(top_k * 8, 20))
            if children:
                return self._expand_to_parents(children, top_k)

        # Fallback: busca semântica direta (modo clássico ou sem chunks 'child').
        return self._raw_query(query, n_results=top_k)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenização léxica simples (minúsculas + termos alfanuméricos unicode)."""
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def _ensure_bm25(self) -> None:
        """Constrói (e cacheia) o índice BM25 sobre os fragmentos 'child'."""
        if self._bm25 is not None:
            return
        from rank_bm25 import BM25Okapi

        got = self._collection.get(where={"chunk_type": "child"})
        ids = got.get("ids", []) or []
        docs = got.get("documents", []) or []
        metas = got.get("metadatas", []) or []

        self._bm25_child_ids = ids
        self._bm25_child_info = {
            ids[i]: (docs[i], metas[i]) for i in range(len(ids))
        }
        corpus = [self._tokenize(d) for d in docs] or [[""]]
        self._bm25 = BM25Okapi(corpus)

    def _hybrid_child_search(self, query: str, pool: int) -> list[dict]:
        """
        Busca híbrida densa + léxica (BM25) sobre os fragmentos 'child',
        fundindo os rankings por Reciprocal Rank Fusion (RRF).

        Returns: lista de dicts de 'child' ordenada pelo escore fundido.
        """
        # 1. Ramo denso (semântico) — ChromaDB restrito aos 'child'.
        dense = self._raw_query(
            query, n_results=pool, where={"chunk_type": "child"}
        )
        if not dense:
            return []  # sem chunks hierárquicos → deixa o chamador cair no clássico

        # 2. Ramo léxico (BM25).
        self._ensure_bm25()
        bm25_ranked_ids: list[str] = []
        if self._bm25_child_ids:
            scores = self._bm25.get_scores(self._tokenize(query))
            order = sorted(
                range(len(self._bm25_child_ids)),
                key=lambda i: scores[i],
                reverse=True,
            )[:pool]
            bm25_ranked_ids = [self._bm25_child_ids[i] for i in order]

        # 3. Fusão RRF: score(doc) = Σ 1 / (k + rank), k=60 (padrão da literatura).
        K = 60
        fused: dict[str, float] = {}
        dense_info = {c["id"]: c for c in dense}
        for rank, c in enumerate(dense):
            fused[c["id"]] = fused.get(c["id"], 0.0) + 1.0 / (K + rank)
        for rank, cid in enumerate(bm25_ranked_ids):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (K + rank)

        ordered_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)

        # 4. Materializa os 'child' na ordem fundida (dados do ramo denso ou do BM25).
        children: list[dict] = []
        for cid in ordered_ids:
            if cid in dense_info:
                children.append(dense_info[cid])
            elif cid in self._bm25_child_info:
                content, metadata = self._bm25_child_info[cid]
                children.append({
                    "id": cid,
                    "content": content,
                    "metadata": metadata,
                    "distance": 999.0,  # encontrado só pelo BM25 (sem distância densa)
                })
        return children

    def _raw_query(
        self, query: str, n_results: int, where: dict | None = None
    ) -> list[dict]:
        """Executa a query no ChromaDB e normaliza o formato de saída."""
        results = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
        )

        formatted_results: list[dict] = []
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

    def _expand_to_parents(self, children: list[dict], top_k: int) -> list[dict]:
        """
        Converte acertos de fragmentos pequenos ('child') nas janelas amplas das
        seções-pai ('parent'), preservando a melhor distância e deduplicando pais.
        """
        # Ordem dos pais pela melhor (menor) distância de seus filhos.
        ordered_parent_ids: list[str] = []
        best_distance: dict[str, float] = {}
        for child in children:
            parent_id = child["metadata"].get("parent_id", "")
            if not parent_id:
                continue
            if parent_id not in best_distance:
                ordered_parent_ids.append(parent_id)
                best_distance[parent_id] = child.get("distance", 999.0)

        selected = ordered_parent_ids[:top_k]
        if not selected:
            return []

        fetched = self._collection.get(ids=selected)
        by_id = {
            fetched["ids"][i]: (fetched["documents"][i], fetched["metadatas"][i])
            for i in range(len(fetched.get("ids", [])))
        }

        results: list[dict] = []
        for parent_id in selected:
            if parent_id not in by_id:
                continue
            content, metadata = by_id[parent_id]
            results.append({
                "id": parent_id,
                "content": content,
                "metadata": metadata,
                "distance": best_distance[parent_id],
            })
        return results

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
        # Invalida o índice léxico em cache.
        self._bm25 = None
