import pytest
from src.ingestion.models import Document, DocumentMetadata
from src.indexing.chunker import MarkdownChunker
from src.indexing.models import DocumentChunk


def test_markdown_chunker_basic_split():
    # Setup
    metadata = DocumentMetadata(
        source_path="oop.md",
        title="OOP Intro",
        tags=["programming", "oop"]
    )
    content = """# Programação Orientada a Objetos

Conceitos iniciais.

## Encapsulamento
Proteção de dados internos.

### Exemplo
Código em python.
"""
    doc = Document(content=content, metadata=metadata)
    chunker = MarkdownChunker()

    # Execute
    chunks = chunker.chunk_document(doc)

    # Assert
    # Esperamos 3 chunks:
    # 1. "# Programação Orientada a Objetos" + "Conceitos iniciais."
    # 2. "## Encapsulamento" + "Proteção de dados internos."
    # 3. "### Exemplo" + "Código em python."
    assert len(chunks) == 3
    
    # Valida Chunk 1
    assert chunks[0].heading_path == ["Programação Orientada a Objetos"]
    assert "# Programação Orientada a Objetos" in chunks[0].content
    assert "Conceitos iniciais." in chunks[0].content
    assert chunks[0].tags == ["programming", "oop"]

    # Valida Chunk 2
    assert chunks[1].heading_path == ["Programação Orientada a Objetos", "Encapsulamento"]
    assert "## Encapsulamento" in chunks[1].content
    assert "Proteção de dados internos." in chunks[1].content

    # Valida Chunk 3
    assert chunks[2].heading_path == ["Programação Orientada a Objetos", "Encapsulamento", "Exemplo"]
    assert "### Exemplo" in chunks[2].content
    assert "Código em python." in chunks[2].content


def test_markdown_chunker_no_headings():
    # Setup
    metadata = DocumentMetadata(
        source_path="simple.md",
        title="Simple Note",
        tags=["simple"]
    )
    content = "Apenas uma linha simples de conteúdo sem cabeçalhos."
    doc = Document(content=content, metadata=metadata)
    chunker = MarkdownChunker()

    # Execute
    chunks = chunker.chunk_document(doc)

    # Assert
    # Deve gerar um único chunk com heading_path vazio
    assert len(chunks) == 1
    assert chunks[0].heading_path == []
    assert chunks[0].content == "Apenas uma linha simples de conteúdo sem cabeçalhos."
    assert chunks[0].source_path == "simple.md"


def test_markdown_chunker_initial_text_before_headings():
    # Setup
    metadata = DocumentMetadata(
        source_path="intro.md",
        title="Intro Note",
        tags=["intro"]
    )
    content = """Texto introdutório que fica antes do primeiro heading.

# Primeiro Heading
Conteúdo do primeiro cabeçalho.
"""
    doc = Document(content=content, metadata=metadata)
    chunker = MarkdownChunker()

    # Execute
    chunks = chunker.chunk_document(doc)

    # Assert
    # Deve gerar 2 chunks: o primeiro sem heading_path, o segundo com ["Primeiro Heading"]
    assert len(chunks) == 2
    assert chunks[0].heading_path == []
    assert chunks[0].content == "Texto introdutório que fica antes do primeiro heading."
    
    assert chunks[1].heading_path == ["Primeiro Heading"]
    assert "# Primeiro Heading" in chunks[1].content
    assert "Conteúdo do primeiro cabeçalho." in chunks[1].content
