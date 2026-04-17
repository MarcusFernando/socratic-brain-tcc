# Assistente Socrático com RAG — TCC

> **Título:** Arquitetura de um Assistente Socrático Baseado em RAG para Otimização de Sistemas de Gestão de Conhecimento Pessoal

## Visão Geral

Este repositório contém o código-fonte, documentação e notebooks do TCC que propõe e valida uma arquitetura de Assistente Socrático orientado por Retrieval-Augmented Generation (RAG), aplicado à otimização de Sistemas de Gestão de Conhecimento Pessoal (PKM — Personal Knowledge Management).

O assistente utiliza o método socrático (perguntas guiadas, contra-exemplos, reflexão crítica) combinado com RAG para recuperar contexto relevante da base de conhecimento pessoal do usuário (ex.: Obsidian, Notion, PDFs) e gerar interações que promovem aprendizado profundo.

## Estrutura do Projeto

```
socratic-assistant/
├── src/                    # Código principal do sistema RAG
│   ├── rag/                # Pipeline de indexação e retrieval
│   ├── socratic/           # Lógica do método socrático (prompts, dialética)
│   ├── pkm/                # Conectores para Obsidian, Markdown, PDF
│   └── api/                # FastAPI — interface do assistente
├── docs/
│   └── tcc/                # Capítulos do TCC em Markdown (ABNT-compatível)
├── data/
│   ├── raw/                # Documentos originais (PKM vault, PDFs)
│   └── processed/          # Chunks indexados e embeddings
├── notebooks/              # Experimentos e análises exploratórias
├── venv/                   # Ambiente Python (não versionado)
├── requirements.txt
├── .gitignore
└── README.md
```

## Tecnologias Principais

| Camada         | Tecnologia                         |
|----------------|------------------------------------|
| LLM            | Gemini / GPT-4o / LLaMA-3         |
| Embeddings     | `sentence-transformers` / OpenAI   |
| Vector Store   | ChromaDB / FAISS                   |
| Orquestração   | LangChain                          |
| PKM Source     | Obsidian (Markdown), PDF           |
| Interface      | Streamlit / FastAPI                |

## Setup Rápido

```powershell
# Ativar ambiente
.\venv\Scripts\Activate.ps1

# Instalar dependências
pip install -r requirements.txt

# Copiar e configurar variáveis de ambiente
copy .env.example .env
```

## Status

- [x] Estrutura inicial do projeto
- [ ] Conectores PKM (Obsidian → chunks)
- [ ] Pipeline RAG base
- [ ] Motor socrático (prompt templates)
- [ ] Avaliação experimental
- [ ] Escrita do TCC

## Autor

TCC — Graduação/Pós  
Orientador: _a definir_
