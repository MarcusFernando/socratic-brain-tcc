"""
Módulo de Segurança — Camada de Ingestão
=========================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Este módulo implementa as mitigações de segurança do OWASP Top 10
    relevantes para um sistema que lê arquivos do filesystem.

    Por que um módulo separado para segurança?
    - Princípio SOLID: Single Responsibility (S)
      → A validação de segurança não é responsabilidade do parser
    - Princípio SOLID: Open/Closed (O)
      → Novas validações podem ser adicionadas sem alterar parsers
    - Auditabilidade: o revisor/banca pode auditar TODA a segurança
      em um único arquivo

    Riscos mitigados:
    ┌──────────────────────────────────────────────────────────────┐
    │ OWASP A01 — Path Traversal                                   │
    │ Ataque: ../../../../etc/passwd como nome de arquivo          │
    │ Defesa: PathValidator.validate() resolve e confina o caminho │
    ├──────────────────────────────────────────────────────────────┤
    │ OWASP A05 — Injection via YAML                               │
    │ Ataque: YAML com !!python/object para execução de código     │
    │ Defesa: yaml.safe_load() NUNCA yaml.load()                  │
    ├──────────────────────────────────────────────────────────────┤
    │ OWASP A08 — Unsafe Deserialization                           │
    │ Ataque: Frontmatter malicioso com objetos Python serializados│
    │ Defesa: safe_load + validação de tipos via Pydantic          │
    └──────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from loguru import logger


class PathValidator:
    """
    Valida e confina caminhos de arquivo dentro de um diretório base.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        Este é o componente mais crítico de segurança do módulo de ingestão.
        Sem ele, um atacante poderia:

        1. Criar um arquivo .md com nome "../../../../etc/shadow"
        2. O sistema tentaria ler /etc/shadow (arquivo de senhas do Linux)
        3. Os dados sensíveis seriam indexados no vector store

        A defesa usa Path.resolve() que:
        - Resolve symlinks (links simbólicos maliciosos)
        - Remove "../" e "./" do caminho
        - Retorna o caminho absoluto canônico

        Depois, verificamos se o caminho canônico COMEÇA com o
        diretório base canônico. Se não começar → bloqueado.

        Referência: CWE-22 (Path Traversal)
        https://cwe.mitre.org/data/definitions/22.html

    Exemplo de uso:
        >>> validator = PathValidator(base_dir=Path("data/raw"))
        >>> validator.validate(Path("data/raw/notas/python.md"))  # ✅ OK
        >>> validator.validate(Path("../../etc/passwd"))           # ❌ Erro

    Args:
        base_dir: Diretório raiz permitido. Todos os caminhos devem
                  estar dentro (ou ser descendentes) deste diretório.
    """

    def __init__(self, base_dir: Path) -> None:
        # resolve() garante caminho absoluto canônico desde a inicialização
        self._base_dir = base_dir.resolve()

        if not self._base_dir.exists():
            raise FileNotFoundError(
                f"Diretório base não encontrado: {self._base_dir}. "
                f"Crie a pasta ou verifique o caminho."
            )

        if not self._base_dir.is_dir():
            raise NotADirectoryError(
                f"O caminho base deve ser um diretório, não um arquivo: "
                f"{self._base_dir}"
            )

        logger.info(
            "PathValidator inicializado | base_dir='{}'",
            self._base_dir
        )

    def validate(self, file_path: Path) -> Path:
        """
        Valida se o caminho está dentro do diretório base.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            O fluxo de validação segue o princípio Fail-Closed (OWASP A10):
            1. Resolve o caminho (remove ../ e symlinks)
            2. Verifica se está dentro do base_dir
            3. Se NÃO estiver → lança exceção (BLOQUEIA)
            4. Se estiver → retorna o caminho seguro

            ⚠️ Note que usamos is_relative_to() (Python 3.9+) que é
            mais seguro que string comparison (evita falsos positivos
            como "/data/raw_malicious" passando por "/data/raw").

        Args:
            file_path: Caminho do arquivo a ser validado.

        Returns:
            Path resolvido e validado.

        Raises:
            PermissionError: Se o caminho estiver fora do base_dir.
            FileNotFoundError: Se o arquivo não existir.
        """
        resolved = file_path.resolve()

        # Verificação principal: o caminho está dentro do base_dir?
        if not resolved.is_relative_to(self._base_dir):
            logger.warning(
                "⚠️  PATH TRAVERSAL BLOQUEADO | "
                "tentativa='{}' | resolvido='{}' | base='{}'",
                file_path, resolved, self._base_dir
            )
            raise PermissionError(
                f"Acesso negado: o caminho '{file_path}' está fora do "
                f"diretório permitido '{self._base_dir}'. "
                f"Possível tentativa de Path Traversal (CWE-22)."
            )

        if not resolved.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {resolved}"
            )

        return resolved

    @property
    def base_dir(self) -> Path:
        """Retorna o diretório base (somente leitura)."""
        return self._base_dir


class YamlSafeLoader:
    """
    Wrapper para parsing seguro de YAML frontmatter.

    OBSERVAÇÃO DE AUDITORIA (TCC):
        O YAML padrão do Python (yaml.load) é PERIGOSO porque permite
        a deserialização de objetos Python arbitrários. Exemplo de ataque:

        ```yaml
        ---
        title: !!python/object/apply:os.system ['rm -rf /']
        ---
        ```

        Com yaml.load() padrão, esse frontmatter EXECUTARIA o comando.
        Com yaml.safe_load(), ele apenas retorna um erro de parsing.

        Este wrapper garante que:
        1. TODO parsing YAML do projeto passe por safe_load()
        2. Erros de parsing são tratados graciosamente (Fail-Closed)
        3. O retorno é sempre dict ou dict vazio (nunca None)

        Referência: CWE-502 (Deserialization of Untrusted Data)
        https://cwe.mitre.org/data/definitions/502.html

    Por que um wrapper e não chamar safe_load() direto?
        - Centralização: se a estratégia de parsing mudar, muda em um lugar
        - Logging: toda tentativa de parsing é registrada
        - Consistência: retorno sempre dict, nunca None
        - Testabilidade: mock fácil nos testes unitários
    """

    @staticmethod
    def parse(yaml_string: str, source: str = "unknown") -> dict[str, Any]:
        """
        Parseia uma string YAML de forma segura.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Usa yaml.safe_load() que APENAS permite tipos nativos:
            - str, int, float, bool, None
            - list, dict
            - datetime

            NÃO permite: objetos Python, funções, comandos do sistema.

        Args:
            yaml_string: String contendo YAML a ser parseado.
            source: Identificador da origem (para logging).

        Returns:
            dict com os dados parseados, ou dict vazio se inválido.
        """
        if not yaml_string or not yaml_string.strip():
            return {}

        try:
            result = yaml.safe_load(yaml_string)

            # safe_load pode retornar None para YAML vazio
            # ou tipos inesperados (string pura, lista)
            if not isinstance(result, dict):
                logger.warning(
                    "YAML parseado não é um dict | source='{}' | tipo='{}'",
                    source, type(result).__name__
                )
                return {}

            logger.debug(
                "YAML parseado com sucesso | source='{}' | keys={}",
                source, list(result.keys())
            )
            return result

        except yaml.YAMLError as err:
            logger.warning(
                "Erro ao parsear YAML (safe_load) | source='{}' | erro='{}'",
                source, str(err)
            )
            return {}
