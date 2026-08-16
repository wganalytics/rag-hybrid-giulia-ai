import os
from typing import List, Dict
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from shared.infra.lib.observatory import track_step

from .llm_factory import get_llm, resolve_model, resolve_provider

load_dotenv()

class FusionEngine:
    def __init__(self, retriever, provider: str = None, model: str = None):
        self.retriever = retriever
        self.tracker = getattr(retriever, 'tracker', None)
        # provider/modelo vêm da fábrica: sem argumento, usa LLM_PROVIDER do .env.
        self.provider = resolve_provider(provider)
        self.model_name = resolve_model(self.provider, model)
        self.llm = get_llm(self.provider, self.model_name, temperature=0.0)
        
        # Prompt para RAG-Fusion
        self.query_gen_prompt = ChatPromptTemplate.from_template(
            "Você é um assistente de IA focado em recuperação de informação. "
            "Gere 3 variações da pergunta original para capturar diferentes nuances semânticas e léxicas. "
            "Retorne apenas as perguntas, uma por linha.\n\n"
            "Pergunta Original: {question}"
        )
        self.query_gen_chain = self.query_gen_prompt | self.llm | StrOutputParser()

    @track_step("query_expansion")
    def generate_queries(self, original_query: str) -> List[str]:
        response = self.query_gen_chain.invoke({"question": original_query})
        queries = [q.strip() for q in response.split("\n") if q.strip()]
        return [original_query] + queries[:3]

    @track_step("reciprocal_rank_fusion")
    def reciprocal_rank_fusion(self, results: List[List[Document]], k=60):
        """Implementação do algoritmo RRF."""
        fused_scores = {}
        for docs in results:
            for rank, doc in enumerate(docs):
                doc_content = doc.page_content
                if doc_content not in fused_scores:
                    fused_scores[doc_content] = (doc, 0)
                
                # Formula RRF: score = sum(1 / (k + rank))
                current_doc, score = fused_scores[doc_content]
                fused_scores[doc_content] = (current_doc, score + 1 / (k + rank))

        # Ordena por score descendente
        reranked_results = sorted(fused_scores.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, score in reranked_results]

    def hybrid_fusion_retrieve(self, query: str):
        # 1. Gera variações da query
        queries = self.generate_queries(query)
        
        # 2. Busca para cada query
        all_results = []
        for q in queries:
            all_results.append(self.retriever.retrieve(q))
            
        # 3. Combina via RRF
        return self.reciprocal_rank_fusion(all_results)
