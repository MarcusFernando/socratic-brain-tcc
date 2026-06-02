import pytest
from pathlib import Path
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.parsers import MarkdownParser


def test_pipeline_integration(tmp_path: Path):
    # Setup - Create a mock vault structure
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()

    # 1. Valid markdown note
    note1 = vault_dir / "valid_note.md"
    note1.write_text("""---
title: Note One
tags: [test, integration]
---
# Main Header
Hello world from note one.
""", encoding="utf-8")

    # 2. Another valid markdown note
    note2 = vault_dir / "another_note.md"
    note2.write_text("""# Header Two
Note two contents referring to [[valid_note]].
""", encoding="utf-8")

    # 3. Unsupported file type
    unsupported = vault_dir / "image.png"
    unsupported.write_text("binary image data")

    # 4. Malformed markdown note (fails parsing cleanly)
    malformed = vault_dir / "malformed.md"
    malformed.write_text("""---
title: Malformed
tags: [unclosed, tag
---
""", encoding="utf-8")

    # Initialize Pipeline
    pipeline = IngestionPipeline(
        vault_dir=vault_dir,
        parsers=[MarkdownParser()]
    )

    # Execute
    documents, report = pipeline.run()

    # Assert
    assert len(documents) == 2  # note1 and note2 (malformed is empty/malformed and image.png is unsupported)
    assert report.total_files_found == 4
    assert report.total_parsed_ok == 2
    assert report.total_skipped_unsupported == 1
    assert report.total_parse_failed == 1
    assert report.total_security_blocked == 0

    titles = [doc.metadata.title for doc in documents]
    assert "Note One" in titles
    assert "Header Two" in titles
