# Assistente Socrático com RAG — TCC

[![testes](https://github.com/MarcusFernando/socratic-brain-tcc/actions/workflows/testes.yml/badge.svg?branch=main)](https://github.com/MarcusFernando/socratic-brain-tcc/actions/workflows/testes.yml)

> **Título:** Arquitetura de um Assistente Socrático Baseado em RAG para Otimização de Sistemas de Gestão de Conhecimento Pessoal

## Visão Geral

Este repositório contém o código-fonte, documentação e notebooks do TCC que propõe e valida uma arquitetura de Assistente Socrático orientado por Retrieval-Augmented Generation (RAG), aplicado à otimização de Sistemas de Gestão de Conhecimento Pessoal (PKM — Personal Knowledge Management).

O assistente utiliza o método socrático (perguntas guiadas, contra-exemplos, reflexão crítica) combinado com RAG para recuperar contexto relevante da base de conhecimento pessoal do usuário (ex.: Obsidian, Notion, PDFs) e gerar interações que promovem aprendizado profundo.

## Estrutura do Projeto

```
socratic-assistant/
├── src/
│   ├── __init__.py
│   ├── ingestion/                # Camada 1: Ingestão de documentos
│   │   ├── models.py             # Document, DocumentMetadata (Pydantic)
│   │   ├── parsers.py            # BaseParser (ABC), MarkdownParser
│   │   ├── security.py           # PathValidator, YamlSafeLoader (OWASP)
│   │   └── pipeline.py           # IngestionPipeline (orquestrador)
│   ├── indexing/                  # Camada 2: Chunking e Indexação Vetorial
│   │   ├── models.py             # DocumentChunk (Pydantic)
│   │   ├── chunker.py            # MarkdownChunker (heading-based)
│   │   ├── vector_store.py       # ChromaVectorStore + Embedding Providers
│   │   └── pipeline.py           # IndexingPipeline (orquestrador integrado)
│   ├── socratic/                  # Camada 3: Motor Socrático (Inferência)
│   │   ├── prompts.py            # System/User templates (KV Cache otimizado)
│   │   └── brain.py              # SocraticBrain (orquestra LLM + RAG)
│   ├── api/                       # Camada 4: API REST
│   │   └── main.py               # FastAPI — endpoint /query
│   └── ui/                        # Camada 5: Interface de Usuário
│       └── app.py                # Streamlit — chat + telemetria RAG
├── docs/
│   ├── tcc/                       # Referência rápida dos capítulos
│   ├── diagramas/                 # Diagramas Mermaid autorais
│   └── screenshots/               # Capturas de tela para documentação
├── data/
│   ├── raw/                       # Vault Obsidian (notas .md de entrada)
│   └── processed/                 # Chunks indexados e embeddings (ChromaDB)
├── tests/                         # Suíte de testes unitários e integração
├── Dockerfile.api                 # Container da API FastAPI
├── Dockerfile.ui                  # Container da Interface Streamlit
├── docker-compose.yml             # Orquestração de serviços
├── .env.example                   # Template de variáveis de ambiente
├── requirements.txt
├── .gitignore
└── README.md
```

## Arquitetura em Camadas

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌──────────┐    ┌──────────┐
│  Ingestão   │───▸│  Indexação        │───▸│  Inferência     │───▸│  API     │───▸│  UI      │
│  (Markdown) │    │  (Chunk + Chroma) │    │  (SocraticBrain)│    │ (FastAPI)│    │(Streamlit│
└─────────────┘    └──────────────────┘    └─────────────────┘    └──────────┘    └──────────┘
```

## Princípios SOLID

| Princípio | Aplicação |
|-----------|-----------|
| **S** — Single Responsibility | `MarkdownParser` só parseia, `MarkdownChunker` só fatia, `SocraticBrain` só raciocina |
| **O** — Open/Closed | Novos parsers (PDF, DOCX) herdam `BaseParser` sem alterar código existente |
| **L** — Liskov Substitution | Qualquer parser filho substitui `BaseParser` no pipeline |
| **I** — Interface Segregation | Interfaces enxutas: cada classe expõe apenas métodos necessários |
| **D** — Dependency Inversion | `ChromaVectorStore` recebe `EmbeddingFunction` abstrata (Strategy Pattern) |

## Observabilidade e Engenharia de Prompt

| Recurso | Implementação |
|---------|---------------|
| **Chain-of-Thought (CoT)** | Tag `<thinking>` força raciocínio investigativo antes da resposta |
| **Telemetria RAG** | Sidebar exibe `heading_path`, `source_path` e distância vetorial |
| **Prompt Caching (KV Cache)** | System prompt estático no topo, variáveis dinâmicas no final |
| **Categorias Socráticas** | Clarificação, Evidência, Pressuposto, Implicação, Perspectiva, Meta-questão |

## Segurança — OWASP Top 10

| Risco | Mitigação |
|-------|-----------|
| **A01** Path Traversal | `PathValidator` confina caminhos dentro de `data/raw/` |
| **A05** Injection | YAML parseado com `yaml.safe_load()` exclusivamente |
| **A08** Unsafe Deserialization | Nenhum `pickle.loads()` ou `yaml.load()` inseguro |
| **A10** Fail-Closed | Arquivos inválidos são logados e ignorados, pipeline continua |

## Tecnologias

| Camada         | Tecnologia                         |
|----------------|-------------------------------------|
| LLM            | Groq (`llama-3.3-70b-versatile`) (primário) / Gemini 2.5 Flash (fallback) |
| Embeddings     | `gemini-embedding-001` (primário) / `all-MiniLM-L6-v2` (fallback local) |
| Vector Store   | ChromaDB (persistente)              |
| Recuperação    | Híbrida — densa (ChromaDB) + léxica (BM25/`rank-bm25`) com fusão RRF |
| PKM Source     | Obsidian (Markdown com frontmatter YAML) |
| API            | FastAPI                             |
| Interface      | Streamlit (chat + telemetria)       |
| Validação      | Pydantic v2                         |
| Logging        | Loguru                              |
| Conteinerização| Docker + Docker Compose             |

## Setup Rápido

```powershell
# 1. Criar e configurar ambiente
python -m venv .venv

# 2. Instalar dependências
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. Configurar variáveis de ambiente
Copy-Item .env.example .env
# Edite o .env com sua GEMINI_API_KEY

# 4. Copiar notas .md do Obsidian para o vault
Copy-Item "C:\caminho\do\seu\vault\*.md" -Destination "data\raw\" -Recurse

# 5. Indexar as notas no banco vetorial
.\.venv\Scripts\python.exe -m src.indexing.pipeline

# 6. Iniciar a API
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 7. Iniciar a Interface (em outro terminal)
.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py
```

### Setup com Docker (alternativo)

```bash
docker compose up --build
# API: http://localhost:8000
# UI:  http://localhost:8501
```

## Status

- [x] Estrutura inicial do projeto
- [x] Módulo de ingestão (Camada 1)
  - [x] Modelos Pydantic (Document, DocumentMetadata)
  - [x] Parser Markdown com extração de backlinks e heading hierarchy
  - [x] Validação de segurança (PathValidator, YamlSafeLoader)
  - [x] Pipeline orquestrador com relatório
- [x] Chunking hierárquico Small-to-Big (parent/child por heading)
- [x] Embedding e indexação em ChromaDB (local padrão / Gemini selecionável via `EMBEDDING_PROVIDER`)
- [x] Busca híbrida: densa (embeddings) + léxica (BM25) com fusão RRF sobre os child chunks, expandindo para a seção-pai
- [x] Motor socrático (SocraticBrain + prompts CoT)
- [x] API FastAPI (endpoint /query + healthcheck)
- [x] Interface Streamlit (chat + telemetria RAG + expansor CoT)
- [x] Conteinerização Docker (Dockerfile.api + Dockerfile.ui + docker-compose.yml)
- [x] Avaliação experimental experimental piloto com Ragas (Faithfulness: 1.0, Context Precision: 0.96, Answer Relevancy: 0.98)
- [ ] Testes E2E da interface

## Autor

**Marcusfernando** — TCC
