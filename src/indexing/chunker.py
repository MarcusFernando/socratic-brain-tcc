"""
Chunker Module — Camada de Indexação
======================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este módulo implementa a estratégia de fatiamento de documentos (Chunking).
    A arquitetura segue o princípio da Inversão de Dependência (SOLID: D):
    
    ┌────────────────────────────────────────────────────────────┐
    │  BaseChunker (ABC)          ← Abstração                    │
    │  └── MarkdownChunker        ← Implementação de Headings    │
    └────────────────────────────────────────────────────────────┘

    Estratégia de Ingestão Obsidian (Abordagem A):
    Fatiar baseado na hierarquia de headings (#, ##, ###) preservando o
    caminho lógico. Isso confere à LLM o contexto contextualizador exato.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from src.ingestion.models import Document
from src.indexing.models import DocumentChunk


class BaseChunker(ABC):
    """
    Interface abstrata para algoritmos de chunking.
    """

    @abstractmethod
    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """
        Fatia um único documento em múltiplos chunks estruturados.
        """
        ...

    def chunk_documents(self, documents: list[Document]) -> list[DocumentChunk]:
        """
        Fatia uma lista de documentos em lote.
        """
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class MarkdownChunker(BaseChunker):
    """
    Fatiador especializado para arquivos Markdown.
    
    OBSERVAÇÃO DE AUDITORIA (TCC):
        Divide o texto original em seções delimitadas por headings Markdown (# até ######).
        Cada seção gera um DocumentChunk contendo:
        1. O conteúdo textual exclusivo daquela seção.
        2. O heading_path contendo os títulos da hierarquia correspondente.
           Ex: ["OOP", "Vantagens", "Mocking"]
        
        Para melhorar a relevância na busca vetorial, o título da seção atual
        é mantido no topo do conteúdo do chunk (âncora semântica).
    """

    # Regex para capturar cabeçalhos Markdown (# até ######)
    # Grupo 1: Os caracteres # (indica nível)
    # Grupo 2: O título do cabeçalho
    _HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """
        Executa o fatiamento baseado na hierarquia de cabeçalhos.
        """
        chunks: list[DocumentChunk] = []
        lines = document.content.splitlines()

        current_heading_path: list[str] = []
        buffer_lines: list[str] = []

        def create_chunk_from_buffer():
            content = "\n".join(buffer_lines).strip()
            if content:
                # Se houver um heading ativo, prepende o título atual no chunk
                # para dar âncora de busca semântica
                chunk_text = content
                if current_heading_path:
                    level = len(current_heading_path)
                    header_prefix = f"{'#' * level} {current_heading_path[-1]}"
                    chunk_text = f"{header_prefix}\n\n{content}"

                chunk = DocumentChunk(
                    parent_document_id=document.id,
                    content=chunk_text,
                    source_path=document.metadata.source_path,
                    heading_path=list(current_heading_path),
                    tags=list(document.metadata.tags)
                )
                chunks.append(chunk)

        for line in lines:
            match = self._HEADING_PATTERN.match(line)
            if match:
                # Encontramos um cabeçalho! Cria chunk com o buffer anterior
                create_chunk_from_buffer()
                buffer_lines.clear()

                # Atualiza a hierarquia de caminhos
                level = len(match.group(1))  # Quantidade de '#'
                title = match.group(2).strip()

                # Corta o caminho atual até o nível anterior ao novo cabeçalho
                # Ex: se estávamos em H3 (nível 3) e lemos um H2 (nível 2),
                # truncamos a lista para ter tamanho 1 (apenas o H1) e adicionamos o novo H2.
                current_heading_path = current_heading_path[:level - 1]
                current_heading_path.append(title)
            else:
                # Linha de conteúdo comum, acumula no buffer
                buffer_lines.append(line)

        # Trata o último bloco pendente no buffer
        create_chunk_from_buffer()

        return chunks
