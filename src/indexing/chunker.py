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

    def __init__(self, child_max_chars: int = 350) -> None:
        """
        Args:
            child_max_chars: Tamanho-alvo (em caracteres) dos fragmentos pequenos
                ('child') gerados na estratégia Small-to-Big. A quebra respeita
                limites de parágrafo, de modo que um bloco nunca é cortado ao meio.
        """
        self.child_max_chars = child_max_chars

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

    # ------------------------------------------------------------------
    # Estratégia Small-to-Big (recuperação hierárquica)
    # ------------------------------------------------------------------
    def chunk_document_hierarchical(self, document: Document) -> list[DocumentChunk]:
        """
        Gera a estrutura Small-to-Big de um documento.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Para cada seção (delimitada por cabeçalho) são produzidos:
            - 1 chunk 'parent': a janela ampla da seção inteira, marcada com
              `chunk_type='parent'`. É o trecho efetivamente entregue ao LLM.
            - N chunks 'child': fragmentos pequenos e semanticamente densos
              (`chunk_type='child'`, com `parent_id` apontando para o pai),
              usados apenas na busca vetorial para maximizar a precisão.

            Na recuperação, o sistema busca pelos 'child' (precisão) e expande
            para o conteúdo do 'parent' (contexto) — exatamente o ciclo
            "recupera pequeno, entrega grande".
        """
        result: list[DocumentChunk] = []
        for parent in self.chunk_document(document):
            parent.chunk_type = "parent"
            result.append(parent)
            result.extend(self._build_children(parent))
        return result

    def chunk_documents_hierarchical(
        self, documents: list[Document]
    ) -> list[DocumentChunk]:
        """Aplica o chunking Small-to-Big em lote."""
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document_hierarchical(doc))
        return all_chunks

    def _build_children(self, parent: DocumentChunk) -> list[DocumentChunk]:
        """
        Fatia o conteúdo de um chunk 'parent' em fragmentos 'child' pequenos.

        A quebra agrupa parágrafos consecutivos até atingir `child_max_chars`,
        nunca dividindo um parágrafo ao meio. O cabeçalho da seção é mantido como
        âncora semântica no topo de cada filho (mesma técnica do chunk clássico).
        """
        lines = parent.content.splitlines()

        # Separa a âncora de cabeçalho (linha 1) do corpo, quando existir.
        header_line = ""
        body = parent.content
        if lines and self._HEADING_PATTERN.match(lines[0]):
            header_line = lines[0]
            body = "\n".join(lines[1:]).strip()

        # Blocos = parágrafos separados por linha em branco.
        blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
        if not blocks:
            return []

        # Agrupa blocos gulosamente respeitando o tamanho-alvo.
        windows: list[str] = []
        current = ""
        for block in blocks:
            if current and len(current) + len(block) + 2 > self.child_max_chars:
                windows.append(current)
                current = block
            else:
                current = f"{current}\n\n{block}" if current else block
        if current:
            windows.append(current)

        children: list[DocumentChunk] = []
        for window in windows:
            child_content = f"{header_line}\n\n{window}" if header_line else window
            children.append(
                DocumentChunk(
                    parent_document_id=parent.parent_document_id,
                    content=child_content,
                    source_path=parent.source_path,
                    heading_path=list(parent.heading_path),
                    tags=list(parent.tags),
                    chunk_type="child",
                    parent_id=parent.id,
                )
            )
        return children
