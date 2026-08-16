from typing import List
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from shared.infra.lib.observatory import track_step


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", tracker=None):
        self.tracker = tracker
        try:
            self.model = CrossEncoder(model_name)
        except Exception as e:
            print(f"Erro ao carregar reranker: {e}")
            self.model = None

    @track_step("reranking")
    def rerank(self, query: str, documents: List[Document], top_n=3) -> List[Document]:
        if not self.model or not documents:
            return documents[:top_n]

        # Prepara pares (query, doc_content)
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Calcula scores
        scores = self.model.predict(pairs)
        
        # Atribui scores aos documentos e ordena
        for doc, score in zip(documents, scores):
            doc.metadata["rerank_score"] = float(score)
            
        sorted_docs = sorted(documents, key=lambda x: x.metadata["rerank_score"], reverse=True)
        return sorted_docs[:top_n]
