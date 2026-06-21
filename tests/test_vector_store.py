import pytest
from pathlib import Path
import chromadb
from src.indexing.models import DocumentChunk
from src.indexing.vector_store import ChromaVectorStore


class MockEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Mock Embedding Function que retorna vetores estáticos de dimensão 384
    para evitar o carregamento do SentenceTransformer nos testes.
    """
    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        return [[0.1] * 384 for _ in input]


def test_vector_store_add_and_query(tmp_path: Path):
    # Setup
    persist_dir = tmp_path / "chroma"
    mock_ef = MockEmbeddingFunction()
    
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name="test_collection",
        embedding_function=mock_ef
    )
    
    chunk1 = DocumentChunk(
        parent_document_id="doc-1",
        content="Python é uma linguagem de programação focada em legibilidade.",
        source_path="python.md",
        heading_path=["Linguagens", "Python"],
        tags=["python", "programming"]
    )
    
    chunk2 = DocumentChunk(
        parent_document_id="doc-2",
        content="O princípio da Responsabilidade Única (SOLID) prega que uma classe deve ter um motivo para mudar.",
        source_path="solid.md",
        heading_path=["Arquitetura", "SOLID"],
        tags=["solid", "clean-code"]
    )

    # Execute - Inserção
    store.add_chunks([chunk1, chunk2])
    
    # Execute - Busca por similaridade
    # A query usará a mesma mock_ef e encontrará os itens
    results = store.similarity_search("python", top_k=2)

    # Assert
    assert len(results) == 2
    
    # Valida formato e presença dos campos estruturados
    result_ids = [res["id"] for res in results]
    assert chunk1.id in result_ids
    assert chunk2.id in result_ids

    # Verifica os metadados reconstruídos em string
    res1 = [r for r in results if r["id"] == chunk1.id][0]
    assert res1["metadata"]["parent_document_id"] == "doc-1"
    assert res1["metadata"]["source_path"] == "python.md"
    assert res1["metadata"]["heading_path"] == "Linguagens > Python"
    assert res1["metadata"]["tags"] == "python, programming"


def test_vector_store_small_to_big_expansion(tmp_path: Path):
    # Setup — um 'parent' (janela ampla) e dois 'child' que apontam para ele
    persist_dir = tmp_path / "chroma"
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name="test_s2b",
        embedding_function=MockEmbeddingFunction()
    )

    parent = DocumentChunk(
        id="parent-1",
        parent_document_id="doc-1",
        content="## Encapsulamento\n\nSeção inteira com todo o contexto da nota.",
        source_path="oop.md",
        heading_path=["OOP", "Encapsulamento"],
        tags=["oop"],
        chunk_type="parent",
    )
    child_a = DocumentChunk(
        parent_document_id="doc-1",
        content="## Encapsulamento\n\nFragmento pequeno A.",
        source_path="oop.md",
        heading_path=["OOP", "Encapsulamento"],
        tags=["oop"],
        chunk_type="child",
        parent_id="parent-1",
    )
    child_b = DocumentChunk(
        parent_document_id="doc-1",
        content="## Encapsulamento\n\nFragmento pequeno B.",
        source_path="oop.md",
        heading_path=["OOP", "Encapsulamento"],
        tags=["oop"],
        chunk_type="child",
        parent_id="parent-1",
    )

    store.add_chunks([parent, child_a, child_b])

    # Execute — a busca deve recuperar pelos filhos e expandir para o pai
    results = store.similarity_search("encapsulamento", top_k=2)

    # Assert — retorna a janela ampla do 'parent', não o fragmento 'child'
    assert len(results) == 1
    assert results[0]["id"] == "parent-1"
    assert results[0]["content"] == parent.content
    assert results[0]["metadata"]["chunk_type"] == "parent"

    # Modo clássico (sem expansão) deve devolver os próprios fragmentos buscados
    raw = store.similarity_search("encapsulamento", top_k=3, expand_to_parent=False)
    assert len(raw) == 3


def test_vector_store_reset(tmp_path: Path):
    # Setup
    persist_dir = tmp_path / "chroma"
    mock_ef = MockEmbeddingFunction()
    
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name="test_collection",
        embedding_function=mock_ef
    )
    
    chunk = DocumentChunk(
        parent_document_id="doc-1",
        content="Qualquer texto.",
        source_path="teste.md"
    )
    
    store.add_chunks([chunk])
    results_before = store.similarity_search("qualquer", top_k=1)
    assert len(results_before) == 1

    # Execute
    store.reset_collection()
    
    # Assert
    results_after = store.similarity_search("qualquer", top_k=1)
    assert len(results_after) == 0
