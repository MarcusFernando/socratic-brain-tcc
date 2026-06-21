"""
Modelos de Dados — Camada de Indexação
=======================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    O modelo `DocumentChunk` representa a unidade de informação recuperável (vetorizada).
    Seguindo o princípio da responsabilidade única (SOLID: S), este modelo
    apenas encapsula os dados e metadados de um fragmento de nota.

    Para o ChromaDB:
    - O banco exige que metadados sejam tipos primitivos simples (str, int, float, bool).
    - Portanto, convertemos coleções (tags, heading_path) em strings canônicas
      antes de exportar para o banco de dados vetorial.
"""

from __future__ import annotations

import uuid
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """
    Representação canônica de um fragmento de nota após o chunking hierárquico.
    """

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Identificador único do chunk (UUID v4)"
    )
    parent_document_id: str = Field(
        ...,
        description="ID do documento pai (Document original)"
    )
    chunk_type: str = Field(
        default="section",
        description=(
            "Papel do chunk na estratégia Small-to-Big: "
            "'parent' (janela ampla da seção, entregue ao LLM), "
            "'child' (fragmento pequeno e denso, usado na busca) ou "
            "'section' (chunk único, modo clássico sem expansão)."
        )
    )
    parent_id: str | None = Field(
        default=None,
        description="ID do chunk-pai (apenas para chunks 'child' do Small-to-Big)"
    )
    content: str = Field(
        ...,
        description="Conteúdo de texto contido neste fragmento específico"
    )
    source_path: str = Field(
        ...,
        description="Nome/caminho relativo do arquivo de origem no vault"
    )
    heading_path: list[str] = Field(
        default_factory=list,
        description="Hierarquia de cabeçalhos contextual do fragmento"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Tags herdadas do documento de origem para filtragem"
    )

    def to_chroma_format(self) -> tuple[str, str, dict]:
        """
        Serializa o chunk para o formato suportado pelo ChromaDB.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Como o ChromaDB rejeita listas nos metadados (como tags e paths),
            esta função de mapeamento converte listas em strings delimitadas.
            Exemplo:
            - tags: ["python", "solid"] -> "python, solid"
            - heading_path: ["OOP", "Encapsulamento"] -> "OOP > Encapsulamento"
        """
        metadata = {
            "parent_document_id": self.parent_document_id,
            "chunk_type": self.chunk_type,
            # ChromaDB não aceita None nos metadados; usamos string vazia.
            "parent_id": self.parent_id or "",
            "source_path": self.source_path,
            "heading_path": " > ".join(self.heading_path),
            "tags": ", ".join(self.tags),
        }
        return self.id, self.content, metadata

    def __repr__(self) -> str:
        headings = " > ".join(self.heading_path) or "Sem Cabeçalho"
        return f"DocumentChunk(source='{self.source_path}', path='{headings}', words={len(self.content.split())})"
