"""
Pipeline de Indexação — Orquestrador Integrado
==============================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este pipeline realiza a ponte entre as duas primeiras camadas do RAG:
    
    1. Ingestão (data/raw/ -> Documents)
    2. Chunking (Documents -> DocumentChunks)
    3. Indexação (DocumentChunks -> ChromaDB)

    Ele serve como ponto de integração limpo (SOLID: S e D).
    O CLI integrado permite executar a indexação inteira do vault e realizar
    consultas de teste para validar o funcionamento da busca vetorial imediatamente.
"""

from __future__ import annotations

import sys
from pathlib import Path
from loguru import logger

from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.parsers import MarkdownParser
from src.indexing.chunker import MarkdownChunker
from src.indexing.vector_store import ChromaVectorStore


class IndexingPipeline:
    """
    Orquestrador unificado das camadas de Ingestão e Indexação Vetorial.
    """

    def __init__(
        self,
        vault_dir: Path,
        persist_dir: Path,
        collection_name: str = "socratic_knowledge",
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.persist_dir = Path(persist_dir)

        # Inicializa a camada de Ingestão (Fase 1)
        self._ingestion_pipeline = IngestionPipeline(
            vault_dir=self.vault_dir,
            parsers=[MarkdownParser()]
        )

        # Inicializa os componentes da camada de Indexação (Fase 2)
        self._chunker = MarkdownChunker()
        self._vector_store = ChromaVectorStore(
            persist_dir=self.persist_dir,
            collection_name=collection_name,
        )

    def run(self, reset: bool = False) -> tuple[int, int]:
        """
        Executa o pipeline fim-a-fim.

        Args:
            reset: Se True, esvazia a base ChromaDB antes de indexar.
        """
        logger.info("🚀 Iniciando Pipeline Integrado de Ingestão e Indexação...")

        if reset:
            self._vector_store.reset_collection()

        # 1. Ingestão
        documents, report = self._ingestion_pipeline.run()
        if not documents:
            logger.warning(
                "Nenhum documento válido foi extraído da ingestão. "
                "Abortando indexação."
            )
            return 0, 0

        # 2. Chunking hierárquico (Small-to-Big: gera chunks 'parent' + 'child')
        chunks = self._chunker.chunk_documents_hierarchical(documents)
        n_parents = sum(1 for c in chunks if c.chunk_type == "parent")
        n_children = sum(1 for c in chunks if c.chunk_type == "child")
        logger.info(
            "Fatiamento Small-to-Big concluído | {} chunks ({} seções-pai + "
            "{} fragmentos-filho) a partir de {} documentos.",
            len(chunks), n_parents, n_children, len(documents)
        )

        # 3. Indexação
        self._vector_store.add_chunks(chunks)

        logger.info("🎉 Pipeline Integrado concluído com sucesso!")
        return len(documents), len(chunks)

    @property
    def vector_store(self) -> ChromaVectorStore:
        """Expõe o banco de dados vetorial para consultas."""
        return self._vector_store


# ============================================================
# PONTO DE ENTRADA — Execução de Carga e Busca Vetorial
# ============================================================
if __name__ == "__main__":
    # Carrega variáveis de ambiente (.env) para usar o mesmo provedor de embeddings da API
    from dotenv import load_dotenv
    load_dotenv()

    # Fix encoding do console Windows (cp1252 → UTF-8)
    sys.stdout.reconfigure(encoding="utf-8")

    # Configuração de Logs
    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<level>{message}</level>"
        ),
        level="INFO",
    )

    vault_path = Path("data/raw")
    chroma_path = Path("data/processed/chroma")

    if not vault_path.exists():
        logger.error("Pasta de entrada 'data/raw' não encontrada.")
        sys.exit(1)

    # Executa o pipeline com Reset automático para evitar duplicar vetores
    pipeline = IndexingPipeline(
        vault_dir=vault_path,
        persist_dir=chroma_path
    )
    
    docs_count, chunks_count = pipeline.run(reset=True)

    print(f"\n✅ Indexação concluída! Documentos: {docs_count} | Chunks: {chunks_count}")

    # Realiza busca vetorial de teste para verificar integridade da recuperação
    print("\n🔍 Executando busca vetorial de teste...")
    test_queries = [
        "O que é encapsulamento?",
        "NoteLoader classDiagram",
    ]

    for query in test_queries:
        print(f"\n👉 Consulta: '{query}'")
        results = pipeline.vector_store.similarity_search(query, top_k=2)
        
        if not results:
            print("   (Nenhum resultado retornado)")
        for idx, res in enumerate(results, 1):
            source = res["metadata"].get("source_path", "Desconhecido")
            path = res["metadata"].get("heading_path", "Sem Cabeçalho")
            distance = res.get("distance", 999.0)
            
            print(f"   [{idx}] Fonte: {source} | Caminho: {path} | Distância: {distance:.4f}")
            print(f"       Trecho: {res['content'].replace(chr(10), '  ')[:120]}...")
