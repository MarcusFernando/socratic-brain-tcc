# Assistente Socrático com RAG — TCC

> **Título:** Arquitetura de um Assistente Socrático Baseado em RAG para Otimização de Sistemas de Gestão de Conhecimento Pessoal

## Visão Geral

Este repositório contém o código-fonte, documentação e notebooks do TCC que propõe e valida uma arquitetura de Assistente Socrático orientado por Retrieval-Augmented Generation (RAG), aplicado à otimização de Sistemas de Gestão de Conhecimento Pessoal (PKM — Personal Knowledge Management).

O assistente utiliza o método socrático (perguntas guiadas, contra-exemplos, reflexão crítica) combinado com RAG para recuperar contexto relevante da base de conhecimento pessoal do usuário (ex.: Obsidian, Notion, PDFs) e gerar interações que promovem aprendizado profundo.

## Estrutura do Projeto

```
socratic-assistant/
├── src/
│   ├── __init__.py
│   └── ingestion/                # Camada 1: Ingestão de documentos
│       ├── __init__.py            # Exports públicos do módulo
│       ├── models.py              # Document, DocumentMetadata (Pydantic)
│       ├── parsers.py             # BaseParser (ABC), MarkdownParser
│       ├── security.py            # PathValidator, YamlSafeLoader (OWASP)
│       └── pipeline.py            # IngestionPipeline (orquestrador)
├── docs/
│   ├── tcc/                       # Referência rápida dos capítulos
│   └── diagramas/                 # Diagramas Mermaid autorais
│       ├── 01-pipeline-etl.md     # Fluxograma do Pipeline ETL
│       └── 02-assistente-socratico.md  # Diagrama de Sequência
├── data/
│   ├── raw/                       # Vault Obsidian (notas .md de entrada)
│   └── processed/                 # Chunks indexados e embeddings
├── notebooks/                     # Experimentos e análises exploratórias
├── .agent_kit/                    # Boas práticas de desenvolvimento
├── venv/                          # Ambiente Python (não versionado)
├── requirements.txt
├── .gitignore
└── README.md
```

## Arquitetura — Princípios SOLID

| Princípio | Aplicação |
|-----------|-----------|
| **S** — Single Responsibility | `MarkdownParser` só parseia, `PathValidator` só valida caminhos |
| **O** — Open/Closed | Novos parsers (PDF, DOCX) herdam `BaseParser` sem alterar código existente |
| **L** — Liskov Substitution | Qualquer parser filho substitui `BaseParser` no pipeline |
| **I** — Interface Segregation | Interfaces enxutas: cada classe expõe apenas métodos necessários |
| **D** — Dependency Inversion | `IngestionPipeline` depende de `BaseParser` (abstração), não de implementações |

## Segurança — OWASP Top 10

| Risco | Mitigação |
|-------|-----------|
| **A01** Path Traversal | `PathValidator` confina caminhos dentro de `data/raw/` |
| **A05** Injection | YAML parseado com `yaml.safe_load()` exclusivamente |
| **A08** Unsafe Deserialization | Nenhum `pickle.loads()` ou `yaml.load()` inseguro |
| **A10** Fail-Closed | Arquivos inválidos são logados e ignorados, pipeline continua |

## Tecnologias Principais

| Camada         | Tecnologia                         |
|----------------|-------------------------------------|
| LLM            | Gemini / GPT-4o / LLaMA-3          |
| Embeddings     | `sentence-transformers` / OpenAI    |
| Vector Store   | ChromaDB / FAISS                    |
| Orquestração   | LangChain                           |
| PKM Source     | Obsidian (Markdown), PDF            |
| Interface      | Streamlit / FastAPI                 |
| Validação      | Pydantic v2                         |
| Logging        | Loguru                              |
| Segurança      | PathValidator + YamlSafeLoader      |

## Setup Rápido

```powershell
# Ativar ambiente
.\venv\Scripts\Activate.ps1

# Instalar dependências
pip install -r requirements.txt

# Copiar notas .md do Obsidian para o vault de teste
# (copie de um vault existente ou crie notas manualmente)
Copy-Item "C:\caminho\do\seu\vault\*.md" -Destination "data\raw\" -Recurse

# Testar o pipeline de ingestão
py -m src.ingestion.pipeline
```

## Status

- [x] Estrutura inicial do projeto
- [x] Módulo de ingestão (Camada 1)
  - [x] Modelos Pydantic (Document, DocumentMetadata)
  - [x] Parser Markdown com extração de backlinks e heading hierarchy
  - [x] Validação de segurança (PathValidator, YamlSafeLoader)
  - [x] Pipeline orquestrador com relatório
  - [x] Dados de teste (3 notas: RAG, GraphRAG, Método Socrático)
- [ ] Hierarchical Chunking (Small-to-Big Window)
- [ ] Embedding e indexação em ChromaDB
- [ ] Motor socrático (prompt templates)
- [ ] API FastAPI
- [ ] Avaliação experimental (Ragas metrics)
- [ ] Interface Streamlit

## Git — Sincronizar com GitHub

```powershell
# 1. Vincular repositório remoto (uma vez)
git remote add origin https://github.com/Marcusfernando/socratic-assistant.git
git branch -M main

# 2. Push inicial
git push -u origin main

# 3. Após cada sessão de trabalho
git add .
git commit -m "feat: descrição da mudança"
git push
```

## Autor

**Marcusfernando** — TCC  
Orientador: _a definir_
