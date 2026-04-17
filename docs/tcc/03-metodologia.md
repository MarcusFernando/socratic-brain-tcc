# 3. Metodologia

## 3.1 Classificação da Pesquisa

- **Natureza:** Aplicada
- **Abordagem:** Qualitativa e Quantitativa (Mixed Methods)
- **Objetivo:** Exploratória e Descritiva
- **Procedimentos:** Pesquisa experimental / Design Science Research

## 3.2 Design Science Research (DSR)

Este trabalho adota o paradigma de **Design Science Research** (Hevner et al., 2004), que orienta a construção e avaliação de artefatos tecnológicos inovadores. As etapas seguidas são:

1. **Identificação do Problema** — subutilização de PKMs, ausência de interação socrática
2. **Definição dos Objetivos** — requisitos do assistente socrático RAG
3. **Design e Desenvolvimento** — arquitetura proposta + protótipo
4. **Demonstração** — integração com vault Obsidian real
5. **Avaliação** — métricas quantitativas (Ragas) + qualitativas (protocolo de think-aloud)
6. **Comunicação** — este TCC

## 3.3 Corpus e Dados

### 3.3.1 Fonte de Dados
- Vault Obsidian pessoal do pesquisador (~[N] notas, [N] palavras)
- PDFs de artigos científicos relevantes ([N] documentos)
- Notas de aula e resumos de livros

### 3.3.2 Pré-processamento
- Limpeza e normalização de Markdown
- Chunking por estratégia semântica (tamanho: [N] tokens, overlap: [N])
- Geração de embeddings via `[modelo escolhido]`

## 3.4 Avaliação

### 3.4.1 Métricas Quantitativas (Ragas)
| Métrica          | Descrição                                      |
|-----------------|------------------------------------------------|
| Faithfulness    | Fidelidade da resposta ao contexto recuperado  |
| Context Recall  | Cobertura dos documentos relevantes            |
| Answer Relevancy| Relevância da resposta à pergunta original     |

### 3.4.2 Avaliação Qualitativa
- Protocolo de think-aloud com [N] participantes
- Análise temática das interações socrático-dialéticas
- Questionário de experiência do usuário (UX)

---

*Referências cruzadas: [[02-referencial-teorico]], [[05-experimentos]]*
