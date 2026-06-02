import pytest
from pathlib import Path
from src.ingestion.parsers import MarkdownParser
from src.ingestion.models import Document


def test_markdown_parser_supported_extensions():
    parser = MarkdownParser()
    assert parser.supported_extensions == {".md", ".markdown"}
    assert parser.can_parse(Path("note.md"))
    assert parser.can_parse(Path("note.markdown"))
    assert not parser.can_parse(Path("document.pdf"))


def test_markdown_parser_successful_parse(tmp_path: Path):
    # Setup
    note_content = """---
title: Minha Nota
tags: [estudo, python]
created: 2026-06-02
---

# Topico Principal

Este é o conteudo da nota com referências a [[outra-nota]] e [[nota-com-alias|Alias]].

## Subtopico
Mais conteudo.
"""
    file_path = tmp_path / "test_note.md"
    file_path.write_text(note_content, encoding="utf-8")

    parser = MarkdownParser()

    # Execute
    doc = parser.parse(file_path)

    # Assert
    assert doc is not None
    assert isinstance(doc, Document)
    assert doc.metadata.title == "Minha Nota"
    assert doc.metadata.tags == ["estudo", "python"]
    assert doc.metadata.backlinks == ["outra-nota", "nota-com-alias"]
    assert doc.metadata.heading_path == ["Topico Principal", "Subtopico"]
    assert "referências a" in doc.content
    assert doc.metadata.word_count > 0


def test_markdown_parser_title_priorities(tmp_path: Path):
    parser = MarkdownParser()

    # Priority 1: Title in Frontmatter
    note_fm = """---
title: Titulo do Frontmatter
---
# Titulo do Heading
"""
    file1 = tmp_path / "note_fm.md"
    file1.write_text(note_fm, encoding="utf-8")
    doc1 = parser.parse(file1)
    assert doc1.metadata.title == "Titulo do Frontmatter"

    # Priority 2: First Heading
    note_heading = """# Titulo do Heading
Algum conteudo.
"""
    file2 = tmp_path / "note_heading.md"
    file2.write_text(note_heading, encoding="utf-8")
    doc2 = parser.parse(file2)
    assert doc2.metadata.title == "Titulo do Heading"

    # Priority 3: Filename
    note_filename = """Algum conteudo sem headings.
"""
    file3 = tmp_path / "meu-arquivo-de-teste.md"
    file3.write_text(note_filename, encoding="utf-8")
    doc3 = parser.parse(file3)
    assert doc3.metadata.title == "Meu Arquivo De Teste"


def test_markdown_parser_empty_content(tmp_path: Path):
    # Setup
    empty_note = """---
title: Vazio
---
"""
    file_path = tmp_path / "empty.md"
    file_path.write_text(empty_note, encoding="utf-8")

    parser = MarkdownParser()

    # Execute
    doc = parser.parse(file_path)

    # Assert
    # It should fail cleanly and return None since the content is empty
    assert doc is None


def test_markdown_parser_tag_normalization(tmp_path: Path):
    parser = MarkdownParser()

    # Case 1: Tags as comma-separated string
    note_str_tags = """---
title: Tags String
tags: estudo, python, rag
---
Conteudo.
"""
    file1 = tmp_path / "tags_str.md"
    file1.write_text(note_str_tags, encoding="utf-8")
    doc1 = parser.parse(file1)
    assert doc1.metadata.tags == ["estudo", "python", "rag"]

    # Case 2: Tags as None
    note_none_tags = """---
title: Tags None
tags:
---
Conteudo.
"""
    file2 = tmp_path / "tags_none.md"
    file2.write_text(note_none_tags, encoding="utf-8")
    doc2 = parser.parse(file2)
    assert doc2.metadata.tags == []
