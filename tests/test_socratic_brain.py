import pytest
from unittest.mock import MagicMock
from pathlib import Path
import chromadb
from src.indexing.models import DocumentChunk
from src.indexing.vector_store import ChromaVectorStore
from src.socratic.brain import SocraticBrain


class MockEmbeddingFunction(chromadb.EmbeddingFunction):
    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        return [[0.1] * 384 for _ in input]


def test_socratic_brain_query_parsing(tmp_path: Path):
    # 1. Setup Mock Vector Store with test data
    persist_dir = tmp_path / "chroma"
    mock_ef = MockEmbeddingFunction()
    
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name="test_socratic",
        embedding_function=mock_ef
    )
    
    chunk = DocumentChunk(
        parent_document_id="doc-123",
        content="Decoradores em Python são funções que envolvem outras funções.",
        source_path="decoradores.md",
        heading_path=["Python", "Decoradores"],
        tags=["python", "oop"]
    )
    store.add_chunks([chunk])
    
    # 2. Setup Socratic Brain
    brain = SocraticBrain(
        vector_store=store,
        provider="gemini",
        model="gemini-1.5-flash",
        top_k=1
    )
    
    # Mock _call_llm to avoid remote API calls
    mock_llm_response = """
<thinking>
O usuário perguntou sobre decoradores. O Documento 1 (decoradores.md) descreve que são funções envolventes.
Vou usar a pergunta de Clarificação para ver se ele compreende a utilidade disso.
</thinking>

<response>
Você mencionou decoradores. Suas notas apontam que são funções envolventes. O que exatamente você quer dizer com isso?
</response>
"""
    brain._call_llm = MagicMock(return_value=mock_llm_response)
    
    # 3. Execute query
    thinking, response, chunks = brain.query("O que são decoradores?")
    
    # 4. Assert
    assert len(chunks) == 1
    assert chunks[0]["content"] == chunk.content
    assert thinking == "O usuário perguntou sobre decoradores. O Documento 1 (decoradores.md) descreve que são funções envolventes.\nVou usar a pergunta de Clarificação para ver se ele compreende a utilidade disso."
    assert response == "Você mencionou decoradores. Suas notas apontam que são funções envolventes. O que exatamente você quer dizer com isso?"
    
    # Verify _call_llm was invoked with expected prompts
    brain._call_llm.assert_called_once()
    args, kwargs = brain._call_llm.call_args
    assert "Decoradores em Python são funções que envolvem outras funções." in args[1]
    assert "O que são decoradores?" in args[1]


def test_socratic_brain_fallback_no_tags(tmp_path: Path):
    # Setup Mock Vector Store
    persist_dir = tmp_path / "chroma"
    mock_ef = MockEmbeddingFunction()
    
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name="test_socratic",
        embedding_function=mock_ef
    )
    
    # Gemini usa o caminho eager (com _call_llm), onde testamos o fallback de tags.
    # (O caminho de tool calling do Groq/OpenAI é validado em testes de integração ao vivo.)
    brain = SocraticBrain(
        vector_store=store,
        provider="gemini",
        model="gemini-1.5-flash",
        top_k=1
    )

    # Mock LLM response that forgets the <response> tags
    raw_response = "Resposta bruta sem tags socráticas formatadas."
    brain._call_llm = MagicMock(return_value=raw_response)
    
    # Execute query
    thinking, response, chunks = brain.query("Explique algo")
    
    # Assert
    assert thinking == ""
    assert response == raw_response
