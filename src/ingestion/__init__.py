"""
Módulo de Ingestão — Socratic RAG Assistant
============================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este módulo é responsável pela Camada 1 da arquitetura: Ingestão.
    Ele transforma arquivos brutos (.md do Obsidian) em objetos Document
    estruturados, prontos para a Camada 2 (Indexação/Chunking).

    Princípio SOLID aplicado aqui:
    - Interface Segregation (I): Exportamos apenas o que é necessário
      para os consumidores do módulo. Detalhes internos (security, etc.)
      ficam encapsulados.

Exports públicos:
    - Document: modelo Pydantic com conteúdo + metadados
    - MarkdownParser: parser especializado para .md
    - IngestionPipeline: orquestrador do fluxo de ingestão
"""

from src.ingestion.models import Document, DocumentMetadata
from src.ingestion.parsers import MarkdownParser, BaseParser
from src.ingestion.pipeline import IngestionPipeline

__all__ = [
    "Document",
    "DocumentMetadata",
    "MarkdownParser",
    "BaseParser",
    "IngestionPipeline",
]
