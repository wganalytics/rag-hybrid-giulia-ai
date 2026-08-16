import os
from typing import List, Optional
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
# langchain_classic pertence à linha 1.x do LangChain, que exige
# langchain-core >= 1.0 — incompatível com o langchain-neo4j usado no
# ecossistema. Na linha 0.3.x o EnsembleRetriever vive aqui.
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from shared.infra.lib.observatory import MetricsTracker, track_step

load_dotenv()

class HybridEngine:
    def __init__(self, tracker: Optional[MetricsTracker] = None):
        self.tracker = tracker or MetricsTracker()
        self.embedding_model = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text:latest"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        self.persist_directory = os.getenv("CHROMA_PATH", "data/vector_db")
        self.vector_db = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_model,
            collection_name=os.getenv("COLLECTION_NAME", "hybrid_rag_collection")
        )
        self.bm25_retriever = None
        self.ensemble_retriever = None
        
        # Initialize with existing docs if any
        self._sync_retrievers()

    def _sync_retrievers(self):
        """Sincroniza o BM25 com os documentos atuais do Chroma."""
        all_docs = self.vector_db.get()
        documents = [
            Document(page_content=text, metadata=meta or {}) 
            for text, meta in zip(all_docs['documents'], all_docs['metadatas'])
        ]

        
        if documents:
            self.bm25_retriever = BM25Retriever.from_documents(documents)
            self.bm25_retriever.k = 5
            
            # Setup Ensemble
            vector_weight = float(os.getenv("VECTOR_WEIGHT", 0.5))
            bm25_weight = float(os.getenv("BM25_WEIGHT", 0.5))
            
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.vector_db.as_retriever(search_kwargs={"k": 5}), self.bm25_retriever],
                weights=[vector_weight, bm25_weight]
            )

    def ingest(self, texts: List[str]):
        """Ingere novos textos no ecossistema híbrido."""
        docs = [Document(page_content=t) for t in texts]
        self.vector_db.add_documents(docs)
        self._sync_retrievers()
        return f"Ingeridos {len(texts)} documentos."

    @track_step("retrieve_hybrid")
    def retrieve(self, query: str) -> List[Document]:
        """Realiza a busca híbrida."""
        if not self.ensemble_retriever:
            return []
        return self.ensemble_retriever.invoke(query)
