import pytest
from unittest.mock import MagicMock, patch
from src.core.hybrid_retriever import HybridEngine
from src.core.fusion_engine import FusionEngine
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_community.chat_models import FakeListChatModel



@pytest.fixture
def mock_docs():
    return [
        Document(page_content="O gato está no tapete", metadata={"id": 1}),
        Document(page_content="O cachorro está no jardim", metadata={"id": 2})
    ]

@patch('src.core.hybrid_retriever.Chroma')
@patch('src.core.hybrid_retriever.OllamaEmbeddings')
@patch('src.core.hybrid_retriever.BM25Retriever')
@patch('src.core.hybrid_retriever.EnsembleRetriever')
def test_hybrid_engine_sync(mock_ensemble, mock_bm25, mock_embeddings, mock_chroma):

    # Setup mocks
    mock_chroma_instance = mock_chroma.return_value
    mock_chroma_instance.get.return_value = {
        'documents': ["Texto 1"],
        'metadatas': [{"source": "test"}]
    }
    
    engine = HybridEngine()
    assert mock_bm25.from_documents.called
    assert engine.vector_db is not None

def test_rrf_algorithm():
    engine = MagicMock()
    fusion = FusionEngine(engine)
    
    doc1 = Document(page_content="A", metadata={})
    doc2 = Document(page_content="B", metadata={})
    
    # Simula resultados de duas queries
    results = [
        [doc1, doc2], # Query 1: A rank 0, B rank 1
        [doc2, doc1]  # Query 2: B rank 0, A rank 1
    ]
    
    fused = fusion.reciprocal_rank_fusion(results)
    # No RRF com empate, a ordem depende da inserção, mas ambos devem estar presentes
    assert len(fused) == 2
    assert fused[0].page_content in ["A", "B"]

@patch('src.core.fusion_engine.ChatOllama')
def test_query_generation(mock_llm):
    # Usa FakeListChatModel que é uma instância real de Runnable
    fake_llm = FakeListChatModel(responses=["Pergunta 1\nPergunta 2\nPergunta 3"])
    mock_llm.return_value = fake_llm
    
    fusion = FusionEngine(MagicMock())
    queries = fusion.generate_queries("Como testar?")
    
    assert len(queries) == 4 # Original + 3 geradas
    assert "Pergunta 1" in queries

