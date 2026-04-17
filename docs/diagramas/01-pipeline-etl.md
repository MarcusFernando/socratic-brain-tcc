# Diagrama 1 — Fluxograma do Pipeline ETL

> Processamento de arquivos Markdown preservando a hierarquia do vault.

```mermaid
graph TD
    A["📄 .md Files<br/><i>Obsidian Vault</i>"]:::input --> B["⚙️ Content-aware ETL<br/><i>Parsing + Metadados</i>"]:::process

    B --> C{"🔀 Chunking<br/>Strategy"}:::decision

    C -->|"Hierarchical<br/>(preserva estrutura)"| D["📐 Small-to-Big Window<br/><i>Child chunks → Parent context</i>"]:::process
    C -->|"Semantic<br/>(por tópico)"| D2["🧠 Semantic Splitting<br/><i>Quebra por fronteiras de sentido</i>"]:::process
    C -->|"Fixed-size<br/>(fallback)"| D3["📏 Token Window<br/><i>512 tokens + overlap</i>"]:::process

    D --> E["🔢 Embedding Model<br/><i>all-MiniLM-L6-v2 /<br/>text-embedding-3-small</i>"]:::model
    D2 --> E
    D3 --> E

    E --> F[("🗄️ Vector Database<br/><i>ChromaDB / FAISS</i>")]:::database

    F --> G["🔍 Metadata Filtering<br/><i>source · tags · date · heading_path</i>"]:::filter

    G --> H["📤 Retrieved Chunks<br/><i>Top-K com contexto hierárquico</i>"]:::output

    %% Anotações
    B -.->|"Resolve [[backlinks]]<br/>Extrai YAML frontmatter<br/>Preserva heading hierarchy"| B

    classDef input fill:#4CAF50,stroke:#2E7D32,color:#fff,stroke-width:2px
    classDef process fill:#2196F3,stroke:#1565C0,color:#fff,stroke-width:2px
    classDef decision fill:#FF9800,stroke:#E65100,color:#fff,stroke-width:2px
    classDef model fill:#9C27B0,stroke:#6A1B9A,color:#fff,stroke-width:2px
    classDef database fill:#607D8B,stroke:#37474F,color:#fff,stroke-width:2px
    classDef filter fill:#00BCD4,stroke:#00838F,color:#fff,stroke-width:2px
    classDef output fill:#8BC34A,stroke:#558B2F,color:#fff,stroke-width:2px
```

## Notas Técnicas

| Etapa | Detalhes |
|-------|----------|
| **Content-aware ETL** | Parseia `.md` preservando hierarquia de headings (`# > ## > ###`), resolve `[[wikilinks]]`, extrai YAML frontmatter como metadados |
| **Small-to-Big Window** | Cada chunk pequeno mantém referência ao chunk pai (seção maior), permitindo que o retriever traga contexto expandido quando necessário |
| **Metadata Filtering** | Permite filtrar por: arquivo de origem, tags do frontmatter, data de criação, caminho hierárquico (`heading_path: "Cap2 > RAG > Pipeline"`) |
