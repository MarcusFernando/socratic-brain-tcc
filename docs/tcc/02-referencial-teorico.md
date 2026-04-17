# 2. Referencial Teórico

## 2.1 Gestão de Conhecimento Pessoal (PKM)

### 2.1.1 Definição e Evolução
*(Toffler, 1980; Nonaka & Takeuchi, 1995; Forte, 2022 — Building a Second Brain)*

### 2.1.2 Ferramentas PKM Modernas
- **Obsidian**: baseado em Markdown local, grafo de conhecimento
- **Roam Research**: banco de dados baseado em blocos com backlinks bidirecionais
- **Notion**: abordagem híbrida wiki/base de dados
- **Logseq**: open-source, outline-based

### 2.1.3 O Problema do "Cemitério de Notas"
*(Matuschak, 2020 — "Why books don't work"; conceito de Evergreen Notes)*

---

## 2.2 Retrieval-Augmented Generation (RAG)

### 2.2.1 Fundamentos
*(Lewis et al., 2020 — "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks")*

O RAG combina dois componentes principais:
- **Retriever**: recupera documentos relevantes de um corpus via similaridade semântica
- **Generator**: LLM que sintetiza uma resposta fundamentada nos documentos recuperados

### 2.2.2 Pipeline RAG Clássico

```
Query → Embedding → Vector Search → Top-K Docs → LLM + Contexto → Resposta
```

### 2.2.3 Variantes e Avanços
- **RAG Corrective (CRAG)**: re-ranking com verificação de relevância
- **Self-RAG**: o modelo decide quando e o que recuperar
- **GraphRAG** (Microsoft, 2024): grafo de conhecimento como estrutura de retrieval
- **Modular RAG**: arquitetura flexível de módulos intercambiáveis

### 2.2.4 Métricas de Avaliação RAG
*(Ragas framework: faithfulness, context recall, answer relevancy)*

---

## 2.3 O Método Socrático

### 2.3.1 Fundamentos Filosóficos
*(Platão — Diálogos; Gadamer — Hermenêutica)*

### 2.3.2 Maiêutica e Aprendizagem Ativa
A maiêutica (arte de "partejar" ideias) como método pedagógico que:
- Estimula a reflexão crítica por meio de perguntas
- Desvela contradições e lacunas no conhecimento do interlocutor
- Conduz à construção autônoma do saber

### 2.3.3 Implementações Computacionais do Método Socrático
*(Collins & Stevens, 1982 — Socratic tutoring systems; ITS — Intelligent Tutoring Systems)*

---

## 2.4 Integração RAG + Diálogo Socrático

### 2.4.1 Lacuna de Pesquisa
*(a identificar na revisão sistemática)*

### 2.4.2 Trabalhos Relacionados
| Trabalho | Ano | Abordagem | Diferencial deste TCC |
|----------|-----|-----------|----------------------|
| ...      | ... | ...       | ...                  |

---

*Referências cruzadas: [[referencias]], [[04-arquitetura]]*
