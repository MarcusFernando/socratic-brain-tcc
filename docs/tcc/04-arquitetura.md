# 4. Arquitetura do Sistema

## 4.1 Visão Geral

*(diagrama — ver diagramas/arquitetura-geral.md)*

A arquitetura proposta é composta por quatro camadas principais:

1. **Camada de Ingestão (PKM Connectors)** — leitura e pré-processamento do vault
2. **Camada de Indexação (RAG Pipeline)** — chunking, embedding e armazenamento vetorial
3. **Camada de Raciocínio (Socratic Engine)** — geração socrática baseada em contexto
4. **Camada de Interface (API/UI)** — exposição via FastAPI e Streamlit

---

## 4.2 Camada de Ingestão

### 4.2.1 Conectores PKM
```
Obsidian Vault (.md) ──┐
PDFs ───────────────────┼──► Loader → Cleaner → Splitter → Chunks
Arquivos Word (.docx) ──┘
```

**Componentes:**
- `ObsidianLoader`: percorre vault, resolve backlinks `[[...]]`
- `PDFLoader` (pypdf): extração de texto com metadados
- `TextSplitter`: estratégia semântica com overlap configurável

### 4.2.2 Estratégia de Chunking
*(justificar escolha: tamanho fixo vs. semântico vs. hierárquico)*

---

## 4.3 Camada de Indexação

### 4.3.1 Geração de Embeddings
- Modelo: `[a definir - sentence-transformers/all-MiniLM-L6-v2 ou text-embedding-3-small]`
- Dimensionalidade: [N]
- Normalização: L2

### 4.3.2 Vector Store
- **ChromaDB** (persistência local) para desenvolvimento
- Esquema de metadados: `{source, title, chunk_id, created_at, tags}`

---

## 4.4 Motor Socrático

### 4.4.1 Tipos de Perguntas Socráticas

| Tipo              | Função                                        | Exemplo Template |
|-------------------|-----------------------------------------------|-----------------|
| Clarificação      | "O que você quer dizer com X?"               | `clarify`       |
| Evidência         | "Que evidências suportam sua afirmação?"     | `evidence`      |
| Pressuposto       | "O que você está assumindo quando diz X?"    | `assumption`    |
| Implicação        | "Se X é verdade, o que isso implica?"        | `implication`   |
| Perspectiva       | "Como outra perspectiva veria isso?"         | `perspective`   |
| Meta-questão      | "Por que essa questão é importante?"         | `meta`          |

### 4.4.2 Prompt Template Principal
*(a detalhar com o template LangChain)*

### 4.4.3 Fluxo de Diálogo
*(diagrama de estados — ver diagramas/fluxo-dialogo.md)*

---

## 4.5 Camada de Interface

- **FastAPI**: endpoints REST para integração
- **Streamlit**: interface de conversação para experimentos
- **Obsidian Plugin** *(trabalho futuro)*: integração nativa via plugin

---

*Referências cruzadas: [[03-metodologia]], [[05-experimentos]]*
