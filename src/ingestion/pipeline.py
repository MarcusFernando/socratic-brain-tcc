"""
Pipeline de Ingestão — Orquestrador
=====================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    O IngestionPipeline é o "maestro" da Camada de Ingestão.
    Ele NÃO parseia arquivos — apenas coordena:

    ┌────────────────────────────────────────────────────────────┐
    │ IngestionPipeline                                          │
    │                                                            │
    │  1. Discovery → Quais arquivos existem no vault?          │
    │  2. Validation → Os caminhos são seguros? (PathValidator) │
    │  3. Parsing → Delega ao parser correto (BaseParser)       │
    │  4. Collection → Agrupa Documents parseados               │
    │  5. Reporting → Estatísticas do processo                  │
    └────────────────────────────────────────────────────────────┘

    Princípios aplicados:
    - SOLID (D): depende de BaseParser (abstração), não de MarkdownParser
    - SOLID (S): apenas orquestra, não parseia nem indexa
    - OWASP (A10): falha por arquivo, não pelo pipeline inteiro
    - Clean Code: logging estruturado, sem side effects inesperados

    Analogia para a banca:
    "O Pipeline é como um bibliotecário. Ele sabe ONDE estão os
     livros (discovery), SE pode pegá-los (validation) e QUEM sabe
     lê-los (parser). Mas ele mesmo não lê nenhum livro."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from src.ingestion.models import Document
from src.ingestion.parsers import BaseParser
from src.ingestion.security import PathValidator


@dataclass
class IngestionReport:
    """
    Relatório de execução do pipeline de ingestão.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Este relatório serve para duas funções:
        1. Debugging técnico: qual arquivo falhou e por quê?
        2. Métricas do TCC: quantos documentos, palavras totais,
           cobertura do vault, etc.

        Por que dataclass e não Pydantic?
        - Relatórios são internos, não passam por API
        - Não precisam de validação de input (dados controlados)
        - dataclass é mais leve para objetos de uso interno
        - Pydantic é para dados de fronteira (input do usuário)
    """
    total_files_found: int = 0
    total_parsed_ok: int = 0
    total_parse_failed: int = 0
    total_skipped_unsupported: int = 0
    total_security_blocked: int = 0
    total_words: int = 0
    failed_files: list[str] = field(default_factory=list)
    blocked_files: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Gera resumo legível do relatório."""
        return (
            f"\n{'='*60}\n"
            f"📊 RELATÓRIO DE INGESTÃO\n"
            f"{'='*60}\n"
            f"  Arquivos encontrados:     {self.total_files_found}\n"
            f"  ✅ Parseados com sucesso:  {self.total_parsed_ok}\n"
            f"  ❌ Falhas no parsing:      {self.total_parse_failed}\n"
            f"  ⏭️  Extensão não suportada: {self.total_skipped_unsupported}\n"
            f"  🚫 Bloqueados (segurança): {self.total_security_blocked}\n"
            f"  📝 Total de palavras:      {self.total_words:,}\n"
            f"{'='*60}"
        )


class IngestionPipeline:
    """
    Orquestrador do fluxo de ingestão de documentos.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        O pipeline segue o padrão Pipes and Filters (arquitetura):
        - Cada "filtro" (validation, parsing) é independente
        - Os dados fluem linearmente: arquivo → validação → parsing → Document
        - Filtros podem ser adicionados/removidos sem refatoração

        Princípio SOLID: Dependency Inversion (D)
        O pipeline recebe parsers via construtor (injeção de dependência).
        Ele NÃO instancia MarkdownParser internamente. Isso permite:
        - Trocar parsers em testes (MockParser)
        - Adicionar novos parsers sem alterar esta classe
        - Configurar parsers diferentes para vaults diferentes

        Segurança:
        - Todo caminho passa por PathValidator ANTES do parsing
        - Arquivo que falha não interrompe outros (isolamento de falha)
        - Relatório registra todos os bloqueios para auditoria

    Args:
        vault_dir: Diretório do vault (data/raw/)
        parsers: Lista de parsers a serem usados

    Exemplo de uso:
        >>> from src.ingestion.parsers import MarkdownParser
        >>> pipeline = IngestionPipeline(
        ...     vault_dir=Path("data/raw"),
        ...     parsers=[MarkdownParser()]
        ... )
        >>> documents, report = pipeline.run()
        >>> print(report.summary())
    """

    def __init__(
        self,
        vault_dir: Path,
        parsers: list[BaseParser],
    ) -> None:
        self._vault_dir = Path(vault_dir)
        self._parsers = parsers
        self._path_validator = PathValidator(base_dir=self._vault_dir)

        # Monta mapa de extensão → parser para lookup rápido O(1)
        self._extension_map: dict[str, BaseParser] = {}
        for parser in parsers:
            for ext in parser.supported_extensions:
                self._extension_map[ext] = parser

        logger.info(
            "Pipeline inicializado | vault='{}' | parsers={} | "
            "extensões_suportadas={}",
            self._vault_dir,
            [type(p).__name__ for p in parsers],
            list(self._extension_map.keys()),
        )

    def run(self) -> tuple[list[Document], IngestionReport]:
        """
        Executa o pipeline completo de ingestão.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Fluxo de execução:
            1. Discovery: rglob("*") percorre todo o vault recursivamente
            2. Para cada arquivo:
               a. Verifica se a extensão é suportada
               b. Valida o caminho (segurança)
               c. Delega ao parser correto
               d. Coleta o Document resultante
            3. Gera relatório com estatísticas

            Tratamento de erros (Fail-Closed por arquivo):
            - Arquivo com extensão não suportada → skip (contabilizado)
            - Arquivo com caminho suspeito → block (contabilizado + logado)
            - Arquivo que falha no parsing → skip (contabilizado + logado)
            - Em NENHUM caso o pipeline inteiro para

        Returns:
            Tupla (lista de Documents, IngestionReport)
        """
        report = IngestionReport()
        documents: list[Document] = []

        # Discovery: encontra todos os arquivos (não-diretórios)
        all_files = [
            f for f in self._vault_dir.rglob("*")
            if f.is_file() and not f.name.startswith(".")
        ]
        report.total_files_found = len(all_files)

        logger.info(
            "🔍 Discovery completo | {} arquivos encontrados em '{}'",
            len(all_files), self._vault_dir
        )

        for file_path in all_files:
            # Passo 1: Verificar extensão suportada
            ext = file_path.suffix.lower()
            parser = self._extension_map.get(ext)

            if parser is None:
                report.total_skipped_unsupported += 1
                logger.debug(
                    "⏭️  Extensão não suportada | path='{}' | ext='{}'",
                    file_path.name, ext
                )
                continue

            # Passo 2: Validação de segurança
            try:
                validated_path = self._path_validator.validate(file_path)
            except (PermissionError, FileNotFoundError) as err:
                report.total_security_blocked += 1
                report.blocked_files.append(str(file_path))
                logger.warning(
                    "🚫 Arquivo bloqueado | path='{}' | motivo='{}'",
                    file_path.name, str(err)
                )
                continue

            # Passo 3: Parsing via parser especializado
            document = parser.parse(validated_path)

            if document is None:
                report.total_parse_failed += 1
                report.failed_files.append(str(file_path.name))
                continue

            documents.append(document)
            report.total_parsed_ok += 1
            report.total_words += document.metadata.word_count

        # Relatório final
        logger.info(report.summary())

        return documents, report


# ============================================================
# PONTO DE ENTRADA — Execução direta para testes rápidos
# ============================================================
if __name__ == "__main__":
    """
    OBSERVAÇÃO DE AUDITORIA (TCC):
        Este bloco permite testar o pipeline diretamente:
        $ py -m src.ingestion.pipeline

        Útil para:
        - Validar que o vault é lido corretamente
        - Conferir os metadados extraídos
        - Verificar logs de segurança
        - Gerar métricas para o capítulo de Experimentos do TCC
    """
    import sys

    # Fix encoding do console Windows (cp1252 → UTF-8)
    sys.stdout.reconfigure(encoding="utf-8")

    # Configuração do Loguru para output legível
    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        level="DEBUG",
    )

    from src.ingestion.parsers import MarkdownParser

    # Caminho padrão do vault
    vault_path = Path("data/raw")

    if not vault_path.exists():
        logger.error(
            "Vault não encontrado em '{}'. "
            "Copie algumas notas .md do Obsidian para esta pasta.",
            vault_path.resolve()
        )
        sys.exit(1)

    # Inicializa pipeline com Dependency Injection
    pipeline = IngestionPipeline(
        vault_dir=vault_path,
        parsers=[MarkdownParser()],  # Extensível: adicione PdfParser() aqui
    )

    # Executa
    docs, report = pipeline.run()

    # Exibe resultados
    print(report.summary())
    print(f"\n📚 Documentos parseados ({len(docs)}):\n")

    for doc in docs:
        print(f"  {doc}")
        if doc.metadata.backlinks:
            print(f"     ↳ Backlinks: {doc.metadata.backlinks}")
        if doc.metadata.tags:
            print(f"     ↳ Tags: {doc.metadata.tags}")
        print()
