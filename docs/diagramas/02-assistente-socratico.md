# Diagrama 2 — Sequência do Assistente Socrático

> Interação ativa para evitar a acumulação passiva de conhecimento.

```mermaid
sequenceDiagram
    autonumber

    participant U as 👤 Usuário
    participant A as 🤖 Assistente Socrático
    participant V as 🗄️ Banco Vetorial<br/>(ChromaDB)
    participant L as 🧠 LLM<br/>(Lógica Socrática)

    rect rgb(66, 133, 244, 0.1)
        Note over U,A: Fase 1 — Input do Usuário
        U->>+A: Faz uma pergunta ou afirmação<br/>("RAG é só busca semântica, certo?")
    end

    rect rgb(52, 168, 83, 0.1)
        Note over A,V: Fase 2 — Retrieval Híbrido
        A->>+V: Busca Híbrida<br/>(Semântica + Léxica BM25)
        Note right of V: Filtra por:<br/>• Relevância semântica<br/>• Tags e metadados<br/>• Heading hierarchy
        V-->>-A: Retorna Top-K chunks<br/>+ notas contraditórias
    end

    rect rgb(251, 188, 4, 0.1)
        Note over A,L: Fase 3 — Raciocínio Socrático
        A->>+L: Envia contexto + Prompt Metacognitivo
        Note right of L: Prompt template:<br/>1. Analisa afirmação do usuário<br/>2. Cruza com evidências recuperadas<br/>3. Identifica lacunas/contradições<br/>4. Seleciona tipo de pergunta socrática<br/>(clarificação / evidência /<br/> pressuposto / implicação)
        L-->>-A: Gera pergunta instigante<br/>+ justificativa interna
    end

    rect rgb(234, 67, 53, 0.1)
        Note over A,U: Fase 4 — Diálogo Socrático
        A->>U: Desafia o usuário com pergunta guiada<br/>("Você mencionou que RAG é só busca semântica.<br/>Mas suas notas sobre GraphRAG mostram<br/>outra abordagem. Como você reconcilia isso?")
    end

    rect rgb(142, 124, 195, 0.1)
        Note over U,L: Fase 5 — Loop Iterativo
        U->>A: Responde / Refina pensamento
        A->>V: Nova busca contextualizada
        V-->>A: Chunks atualizados
        A->>L: Contexto expandido + histórico do diálogo
        L-->>A: Próxima pergunta ou síntese
        A->>U: Continua diálogo ou oferece síntese<br/>("Boa reflexão! Quer que eu resuma<br/>os 3 paradigmas de RAG que você estudou?")
    end
```

## Tipos de Perguntas Socráticas Usadas

| Tipo | Gatilho | Exemplo de Pergunta |
|------|---------|---------------------|
| **Clarificação** | Afirmação vaga ou ambígua | *"O que exatamente você quer dizer com 'funciona bem'?"* |
| **Evidência** | Afirmação sem suporte | *"Quais das suas notas sustentam essa conclusão?"* |
| **Pressuposto** | Premissa implícita detectada | *"Você está assumindo que embeddings capturam contexto relacional. Isso é sempre verdade?"* |
| **Implicação** | Consequência não explorada | *"Se GraphRAG é superior, por que não é o padrão? O que suas notas dizem sobre os trade-offs?"* |
| **Perspectiva** | Visão unilateral | *"Suas anotações de [Paper X] apontam uma limitação que você não mencionou. Considerou isso?"* |
| **Meta-questão** | Reflexão sobre o processo | *"Por que essa distinção entre RAG e GraphRAG é importante para o seu projeto?"* |
