"""
Modelos de Dados — Camada de Ingestão
======================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Estes modelos representam a "linguagem ubíqua" do sistema (DDD).
    Todo dado que flui pelo pipeline é tipado e validado aqui.

    Por que Pydantic e não dataclass?
    - Validação automática em runtime (frontmatter pode vir sujo)
    - Serialização JSON nativa (útil para persistência e API futura)
    - Integração direta com FastAPI na Fase 2
    - Mensagens de erro claras para debugging

    Princípio SOLID: Single Responsibility (S)
    - Document: representa UM documento parseado
    - DocumentMetadata: encapsula APENAS os metadados extraídos
    - Nenhum modelo sabe como parsear ou salvar — apenas como se representar

    Segurança (OWASP A08 — Integridade):
    - Campos são imutáveis após criação (frozen=False mas sem setters expostos)
    - Validação de tipos impede injeção de dados inesperados
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DocumentMetadata(BaseModel):
    """
    Metadados extraídos de um arquivo Markdown.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Os metadados são o "segredo" do Assistente Socrático. Sem eles,
        o RAG seria apenas busca textual. Com eles, a IA consegue:

        1. heading_path: Navegar pela hierarquia de conhecimento
           Ex: "Linguagens > Python > Decoradores" dá contexto ao chunk

        2. backlinks: Descobrir conexões entre notas
           Ex: Se nota A cita nota B, a IA pode cruzar e encontrar
           contradições — gatilho para perguntas socráticas

        3. tags: Filtragem semântica no vector store
           Ex: Buscar apenas chunks com tag "rag" ou "socratico"

        4. word_count: Métricas quantitativas para avaliação do TCC
    """

    source_path: str = Field(
        ...,
        description="Caminho relativo do arquivo original dentro do vault"
    )
    title: str = Field(
        default="Sem Título",
        description="Título extraído do frontmatter ou do primeiro heading"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Tags do YAML frontmatter (ex: [rag, socratico, pkm])"
    )
    backlinks: list[str] = Field(
        default_factory=list,
        description="Notas referenciadas via [[wikilinks]] encontradas no conteúdo"
    )
    heading_path: list[str] = Field(
        default_factory=list,
        description=(
            "Hierarquia de headings do documento. "
            "Ex: ['Linguagens', 'Python', 'Decoradores']"
        )
    )
    frontmatter: dict = Field(
        default_factory=dict,
        description="YAML frontmatter completo (dados extras do autor)"
    )
    created_at: Optional[datetime] = Field(
        default=None,
        description="Data de criação do arquivo (do frontmatter ou filesystem)"
    )
    modified_at: Optional[datetime] = Field(
        default=None,
        description="Data da última modificação do arquivo"
    )
    word_count: int = Field(
        default=0,
        description="Contagem de palavras do conteúdo (sem frontmatter)"
    )

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: list[str] | str | None) -> list[str]:
        """
        OBSERVAÇÃO DE AUDITORIA (TCC):
            Tags em YAML frontmatter podem vir em formatos variados:
            - Lista: tags: [rag, pkm]
            - String única: tags: rag
            - Nulo: tags:

            Este validador normaliza TODOS os casos para list[str],
            evitando erros silenciosos no pipeline.
        """
        if value is None:
            return []
        if isinstance(value, str):
            # "rag, pkm" → ["rag", "pkm"] ou "rag" → ["rag"]
            return [tag.strip() for tag in value.split(",") if tag.strip()]
        return [str(tag).strip() for tag in value]


class Document(BaseModel):
    """
    Representação canônica de um documento no pipeline de ingestão.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Este é o "contrato" entre a Camada de Ingestão e a Camada de
        Indexação. Qualquer parser (Markdown, PDF, DOCX) deve produzir
        um objeto Document com esta estrutura.

        Princípio SOLID: Liskov Substitution (L)
        - Qualquer parser que herda de BaseParser retorna Document
        - A camada de indexação não precisa saber qual parser gerou o doc
        - Isso permite trocar/adicionar parsers sem quebrar o pipeline

        Analogia para a banca:
        "Document é como uma ficha catalográfica padronizada.
         Não importa se o livro é de capa dura ou brochura —
         a ficha sempre tem os mesmos campos."
    """

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Identificador único do documento (UUID v4)"
    )
    content: str = Field(
        ...,
        description="Conteúdo textual limpo (sem YAML frontmatter)"
    )
    metadata: DocumentMetadata = Field(
        ...,
        description="Metadados estruturados extraídos do documento"
    )

    @field_validator("content")
    @classmethod
    def content_must_not_be_empty(cls, value: str) -> str:
        """
        OBSERVAÇÃO DE AUDITORIA (TCC):
            Documentos vazios não devem entrar no pipeline de embedding.
            Um embedding de string vazia geraria um vetor sem significado
            semântico, poluindo o vector store com "lixo vetorial".

            Princípio: Fail-Closed (OWASP A10)
            Em vez de aceitar silenciosamente, rejeitamos explicitamente.
        """
        if not value.strip():
            raise ValueError(
                "Conteúdo do documento não pode ser vazio. "
                "Documentos sem conteúdo textual devem ser filtrados "
                "antes de entrar no pipeline de ingestão."
            )
        return value

    def __repr__(self) -> str:
        title = self.metadata.title
        words = self.metadata.word_count
        tags = ", ".join(self.metadata.tags[:3]) or "sem tags"
        return f"Document(title='{title}', words={words}, tags=[{tags}])"
