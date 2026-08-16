import streamlit as st
import sys
import os

# Adiciona src e INFRA ao path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from src.core.hybrid_retriever import HybridEngine
from src.core.fusion_engine import FusionEngine
from src.core.reranker import Reranker

st.set_page_config(page_title="Hybrid RAG + Fusion", layout="wide")

st.title("🎯 PRJ-07: Motor de Busca de Alta Precisão")
st.markdown("---")

from seletor_llm import selecionar_motor  # mesma pasta do app (Streamlit poe no path)
_provider, _modelo = selecionar_motor()


@st.cache_resource
def load_system(provider: str, modelo: str):
    """Cacheado por provider+modelo: trocar o motor reconstrói o sistema."""
    hybrid = HybridEngine()
    fusion = FusionEngine(hybrid, provider=provider, model=modelo)
    reranker = Reranker(tracker=hybrid.tracker)
    return hybrid, fusion, reranker


hybrid, fusion, reranker = load_system(_provider, _modelo)

# Sidebar para Ingestão
with st.sidebar:
    st.header("📥 Ingestão")
    new_doc = st.text_area("Adicionar novo documento", placeholder="Cole um texto aqui...")
    if st.button("Ingerir"):
        if new_doc:
            with st.spinner("Ingerindo..."):
                msg = hybrid.ingest([new_doc])
                st.success(msg)
        else:
            st.warning("Texto vazio.")

# Main Area
query = st.text_input("🔍 O que você deseja pesquisar?", placeholder="Ex: Como funciona a busca híbrida?")

if query:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📌 Busca Híbrida (Vetor + BM25)")
        with st.spinner("Buscando..."):
            hybrid_results = hybrid.retrieve(query)
            for i, doc in enumerate(hybrid_results[:3]):
                with st.expander(f"Resultado {i+1}"):
                    st.write(doc.page_content)
                    st.caption(f"Metadata: {doc.metadata}")

    with col2:
        st.subheader("🔥 RAG-Fusion + RRF + Re-ranking")
        with st.spinner("Processando pipeline avançado..."):
            hybrid.tracker.start()
            # Fusion
            fusion_results = fusion.hybrid_fusion_retrieve(query)
            # Rerank
            final_results = reranker.rerank(query, fusion_results)
            hybrid.tracker.stop()
            
            for i, doc in enumerate(final_results):
                with st.expander(f"Resultado Top {i+1}"):
                    st.write(doc.page_content)
                    st.info(f"Rerank Score: {doc.metadata.get('rerank_score', 'N/A')}")

    # Exibição de Métricas
    st.markdown("---")
    st.subheader("📊 GARE Observatory - Performance Report")
    report = hybrid.tracker.get_report()
    
    m_col1, m_col2 = st.columns([1, 2])
    m_col1.metric("Total Latency", f"{report['total_latency_sec']}s")
    
    with m_col2:
        st.write("**Latency Breakdown (ms)**")
        st.dataframe(report['breakdown'], use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.write("### Configurações Ativas")
st.sidebar.json({
    "Vector Weight": os.getenv("VECTOR_WEIGHT"),
    "BM25 Weight": os.getenv("BM25_WEIGHT"),
    "Reranker": "CrossEncoder MS-Marco"
})
