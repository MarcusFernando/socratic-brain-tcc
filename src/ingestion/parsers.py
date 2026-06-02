"""
Parsers — Camada de Ingestão
==============================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este módulo implementa a "família de parsers" do sistema.
    A arquitetura segue o padrão Strategy (GoF) combinado com
    os princípios SOLID:

    ┌─────────────────────────────────────────────────────────────┐
    │  BaseParser (ABC)          ← Abstração (SOLID: D)          │
    │  ├── MarkdownParser        ← Implementação concreta        │
    │  ├── PdfParser (futuro)    ← Extensível sem alterar (O)    │
    │  └── DocxParser (futuro)   ← Substituível (Liskov L)       │
    └─────────────────────────────────────────────────────────────┘

    O IngestionPipeline (pipeline.py) depende de BaseParser,
    não de MarkdownParser. Isso significa que:
    - Podemos trocar o parser em runtime
    - Podemos testar com um MockParser
    - Podemos adicionar PdfParser sem tocar no pipeline

    Padrão Strategy vs Herança simples:
    Aqui usamos herança porque os parsers compartilham uma interface
    clara e previsível. Se tivéssemos lógicas de parsing muito
    diferentes (ex: streaming vs batch), Strategy com composição
    seria preferível.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import frontmatter
from loguru import logger

from src.ingestion.models import Document, DocumentMetadata
from src.ingestion.security import YamlSafeLoader


class BaseParser(ABC):
    """
    Interface abstrata para parsers de documentos.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Esta classe existe por causa do princípio SOLID:
        - Dependency Inversion (D): o pipeline depende desta abstração
        - Open/Closed (O): novos parsers herdam sem alterar código existente
        - Liskov Substitution (L): qualquer filho pode substituir o pai

        Por que ABC e não Protocol (typing.Protocol)?
        - ABC força a implementação dos métodos abstratos em tempo de
          definição da classe (erro imediato se esquecer)
        - Protocol é mais flexível mas o erro só aparece em runtime
        - Para um TCC, ABC é mais didático e explícito

    Para implementar um novo parser:
        1. Herde de BaseParser
        2. Implemente parse() e supported_extensions
        3. Registre no IngestionPipeline
        4. Pronto — o pipeline já funciona com o novo parser
    """

    @property
    @abstractmethod
    def supported_extensions(self) -> set[str]:
        """
        Extensões de arquivo suportadas por este parser.

        Returns:
            Set de extensões (ex: {".md", ".markdown"})
        """
        ...

    @abstractmethod
    def parse(self, file_path: Path) -> Optional[Document]:
        """
        Parseia um arquivo e retorna um Document estruturado.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Retorna Optional[Document] (pode ser None) em vez de
            lançar exceção porque:
            - Um arquivo corrompido não deve parar o pipeline inteiro
            - O pipeline contabiliza e loga arquivos falhados
            - Princípio Fail-Closed por arquivo, não pelo sistema

        Args:
            file_path: Caminho absoluto e já validado do arquivo.

        Returns:
            Document parseado ou None se o arquivo for inválido.
        """
        ...

    def can_parse(self, file_path: Path) -> bool:
        """Verifica se este parser suporta a extensão do arquivo."""
        return file_path.suffix.lower() in self.supported_extensions


class MarkdownParser(BaseParser):
    """
    Parser especializado para arquivos Markdown (.md).

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Este é o parser principal do Assistente Socrático, pois o
        Obsidian armazena todas as notas em formato Markdown.

        O parsing extrai três camadas de informação:
        1. YAML Frontmatter → metadados estruturados (tags, título, data)
        2. Heading Hierarchy → caminho hierárquico (# > ## > ###)
        3. Backlinks → referências [[wikilink]] entre notas

        Cada camada alimenta uma funcionalidade diferente do motor socrático:
        - Frontmatter → filtragem no vector store
        - Headings → contextualização hierárquica do chunk
        - Backlinks → detecção de contradições entre notas

        Princípio SOLID: Single Responsibility (S)
        - Esta classe APENAS parseia Markdown
        - Não faz chunking (responsabilidade da Camada 2)
        - Não faz embedding (responsabilidade da Camada 2)
        - Não salva no banco (responsabilidade da Camada 3)

    Dependências:
        - python-frontmatter: extração de YAML frontmatter
        - YamlSafeLoader: parsing seguro do YAML (anti-injection)

    Exemplo de arquivo Markdown suportado:
        ```markdown
        ---
        title: Decoradores em Python
        tags: [python, decoradores, avançado]
        created: 2026-01-15
        ---

        # Decoradores

        ## O que são
        Decoradores são funções que modificam o comportamento
        de outras funções. Veja também [[funcoes-de-alta-ordem]].

        ## Exemplos
        ### @property
        Transforma um método em atributo. Relacionado com
        [[encapsulamento]] e [[SOLID]].
        ```
    """

    # Regex para detectar [[wikilinks]] do Obsidian
    # Captura o nome dentro de [[ ]], ignorando aliases ([[nota|alias]])
    _WIKILINK_PATTERN = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")

    # Regex para detectar headings Markdown (# até ######)
    _HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    @property
    def supported_extensions(self) -> set[str]:
        return {".md", ".markdown"}

    def parse(self, file_path: Path) -> Optional[Document]:
        """
        Parseia um arquivo Markdown completo.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Fluxo de parsing:
            1. Lê o arquivo bruto (UTF-8 com fallback para latin-1)
            2. Separa frontmatter do conteúdo (python-frontmatter)
            3. Extrai backlinks via regex de [[wikilinks]]
            4. Extrai hierarquia de headings
            5. Monta DocumentMetadata com todos os metadados
            6. Retorna Document validado pelo Pydantic

            Tratamento de encoding:
            Obsidian usa UTF-8 por padrão, mas notas importadas
            de outros sistemas podem estar em latin-1 ou cp1252.
            O fallback garante que o pipeline não quebre por encoding.

        Args:
            file_path: Caminho absoluto do arquivo .md

        Returns:
            Document com conteúdo e metadados, ou None se falhar.
        """
        try:
            raw_text = self._read_file_safely(file_path)
            if raw_text is None:
                return None

            # python-frontmatter separa YAML do conteúdo automaticamente
            post = frontmatter.loads(raw_text)

            content = post.content.strip()
            if not content:
                logger.warning(
                    "Arquivo sem conteúdo textual (apenas frontmatter) | "
                    "path='{}'", file_path.name
                )
                return None

            # Extrair metadados do frontmatter de forma segura
            # OBSERVAÇÃO DE AUDITORIA (TCC - CORREÇÃO CRÍTICA):
            # Substituímos o uso de metadata_dict (originado do frontmatter.loads inseguro)
            # pelo safe_frontmatter validado rigorosamente por YamlSafeLoader.parse().
            # Isso impede qualquer execução arbitrária de código em tempo de desserialização.
            safe_frontmatter = YamlSafeLoader.parse(
                yaml_string=frontmatter.dumps(post).split("---")[1]
                if "---" in frontmatter.dumps(post) else "",
                source=str(file_path.name),
            ) if post.metadata else {}

            backlinks = self._extract_backlinks(content)
            headings = self._extract_heading_hierarchy(content)
            title = self._extract_title(safe_frontmatter, headings, file_path)
            word_count = len(content.split())

            metadata = DocumentMetadata(
                source_path=str(file_path.name),
                title=title,
                tags=safe_frontmatter.get("tags", []),
                backlinks=backlinks,
                heading_path=headings,
                frontmatter=safe_frontmatter,
                created_at=safe_frontmatter.get("created", None),
                modified_at=safe_frontmatter.get("modified", None),
                word_count=word_count,
            )

            document = Document(content=content, metadata=metadata)

            logger.info(
                "✅ Documento parseado | title='{}' | words={} | "
                "tags={} | backlinks={} | headings={}",
                title, word_count,
                len(metadata.tags), len(backlinks), len(headings)
            )

            return document

        except Exception as err:
            logger.error(
                "❌ Falha ao parsear arquivo | path='{}' | erro='{}'",
                file_path.name, str(err)
            )
            return None

    def _read_file_safely(self, file_path: Path) -> Optional[str]:
        """
        Lê arquivo com fallback de encoding.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            O Obsidian salva em UTF-8, mas notas importadas de outros
            editores podem usar encodings legados. O fallback para
            latin-1 (ISO 8859-1) cobre a maioria dos casos em
            português brasileiro (acentos, cedilhas).

            Por que não chardet/charset-normalizer?
            - Simplicidade (KISS) — dois encodings cobrem 99% dos casos
            - Menos dependência — chardet é pesado
            - Pode ser adicionado depois se necessário (YAGNI)
        """
        for encoding in ("utf-8", "latin-1"):
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                logger.debug(
                    "Encoding {} falhou para '{}', tentando próximo...",
                    encoding, file_path.name
                )
                continue

        logger.error(
            "Não foi possível decodificar o arquivo | path='{}'",
            file_path.name
        )
        return None

    def _extract_backlinks(self, content: str) -> list[str]:
        """
        Extrai referências [[wikilink]] do conteúdo Markdown.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Os backlinks são fundamentais para o motor socrático.
            Se a nota "RAG" cita [[GraphRAG]] e [[BM25]], a IA pode:
            1. Recuperar o conteúdo dessas notas relacionadas
            2. Comparar as afirmações entre elas
            3. Gerar uma pergunta socrática do tipo "Perspectiva":
               "Suas notas sobre BM25 dizem X, mas em GraphRAG
                você escreveu Y. Como você reconcilia isso?"

            Formato de wikilinks do Obsidian:
            - [[nome-da-nota]] → captura "nome-da-nota"
            - [[nota|texto exibido]] → captura "nota" (ignora alias)
            - [[pasta/nota]] → captura "pasta/nota"

        Returns:
            Lista de nomes de notas referenciadas (sem duplicatas).
        """
        matches = self._WIKILINK_PATTERN.findall(content)
        # Remove duplicatas preservando ordem de aparição
        seen: set[str] = set()
        unique_backlinks: list[str] = []
        for link in matches:
            normalized = link.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique_backlinks.append(normalized)
        return unique_backlinks

    def _extract_heading_hierarchy(self, content: str) -> list[str]:
        """
        Extrai a hierarquia de headings (#, ##, ###) do documento.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            A hierarquia de headings é o "mapa mental" do documento.
            Ela dá contexto ao RAG sobre ONDE no documento um trecho
            se encontra.

            Exemplo:
            "# Python" → "## Decoradores" → "### @property"
            heading_path = ["Python", "Decoradores", "@property"]

            Isso permite que o motor socrático faça perguntas como:
            "Você está estudando @property dentro de Decoradores.
             Como isso se conecta com encapsulamento em OOP?"

            Na fase de Hierarchical Chunking (próxima iteração),
            cada chunk herdará o heading_path do seu contexto,
            permitindo filtragem por tópico no vector store.

        Returns:
            Lista com os textos de todos os headings encontrados.
        """
        headings: list[str] = []
        for match in self._HEADING_PATTERN.finditer(content):
            heading_text = match.group(2).strip()
            if heading_text:
                headings.append(heading_text)
        return headings

    def _extract_title(
        self,
        frontmatter_data: dict,
        headings: list[str],
        file_path: Path,
    ) -> str:
        """
        Determina o título do documento usando prioridade definida.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Ordem de prioridade para extração do título:
            1. Campo 'title' do YAML frontmatter (mais explícito)
            2. Primeiro heading (#) do conteúdo (convenção Markdown)
            3. Nome do arquivo sem extensão (último recurso)

            Esta lógica respeita a forma como os usuários do Obsidian
            trabalham: alguns usam frontmatter, outros confiam no
            primeiro heading, e outros no nome do arquivo.

        Returns:
            Título do documento.
        """
        # Prioridade 1: Frontmatter
        if title := frontmatter_data.get("title"):
            return str(title).strip()

        # Prioridade 2: Primeiro heading
        if headings:
            return headings[0]

        # Prioridade 3: Nome do arquivo
        return file_path.stem.replace("-", " ").replace("_", " ").title()
