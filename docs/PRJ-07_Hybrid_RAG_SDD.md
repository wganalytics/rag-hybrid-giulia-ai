# PRJ-07_Hybrid_RAG — Spec (SDD)

> **Padrão Oficial:** BMAD + SDD + TDD  
> **Última Atualização:** 2026-05-24  
> **Status:** ✅ Concluído | **Jira:** GARE-74

---

## 1. 🏗️ BMAD (Baseline Architecture)

*BM25 + Vector Search + Reciprocal Rank Fusion (RRF) + Multi-Query Expansion.*

```mermaid
graph TD
    User((Usuário)) -->|Query| API[FastAPI]
    API --> Fusion[FusionEngine]

    Fusion -->|1. Query Expansion x3| LLM{{Ollama}}
    LLM -->|3 variações| Fusion

    Fusion -->|2. Retrieve para cada query| Hybrid[HybridEngine\nEnsembleRetriever]
    Hybrid -->|BM25 weight=0.5| BM25[BM25Retriever\nBusca Léxica]
    Hybrid -->|Vector weight=0.5| Chroma[(ChromaDB\nBusca Semântica)]

    BM25 --> Hybrid
    Chroma --> Hybrid
    Hybrid --> Fusion

    Fusion -->|3. RRF Reranking| RRF[Reciprocal Rank Fusion\nk=60]
    RRF -->|Top docs rerankeados| LLM
    LLM -->|Resposta Final| API --> User
```

---

## 2. 📝 SDD (Spec-Driven Development)

### Objetivo Principal
Combinar **busca léxica (BM25)** e **busca semântica (vetorial ChromaDB)** em um único retriever híbrido, com **expansão de queries** (RAG-Fusion) e **reranking via Reciprocal Rank Fusion (RRF)**. Ideal para domínios com terminologia técnica específica onde a busca puramente semântica perde precisão.

### Módulos Essenciais

| Módulo | Responsabilidade |
|--------|-----------------|
| `fusion_engine.py: FusionEngine` | Orquestrador: query expansion → multi-retrieve → RRF reranking |
| `hybrid_retriever.py: HybridEngine` | `EnsembleRetriever` (BM25 + Chroma) com pesos configuráveis |
| `reranker.py` | Utilitário de reranking auxiliar |
| `FusionEngine.generate_queries()` | Gera 3 variações semânticas/léxicas da query original |
| `FusionEngine.reciprocal_rank_fusion()` | Fórmula RRF: `score = Σ 1/(k + rank)`, `k=60` |
| `FusionEngine.hybrid_fusion_retrieve()` | Pipeline completo: expand → retrieve → fuse |
| `HybridEngine._sync_retrievers()` | Sincroniza BM25 com documentos atuais do Chroma |

### Configurações (via `.env`)

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `ENGINE_MODEL_NAME` | `llama3.2:3b` | LLM para query expansion e geração |
| `EMBEDDING_MODEL_NAME` | `nomic-embed-text:latest` | Embeddings Chroma |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endpoint Ollama |
| `CHROMA_PATH` | `data/vector_db` | Diretório ChromaDB |
| `COLLECTION_NAME` | `hybrid_rag_collection` | Nome da coleção Chroma |
| `VECTOR_WEIGHT` | `0.5` | Peso da busca vetorial no Ensemble |
| `BM25_WEIGHT` | `0.5` | Peso da busca BM25 no Ensemble |

### Algoritmo RRF

```python
# Para cada lista de documentos recuperada:
score(doc) = Σ 1 / (k + rank)  # k=60, rank=posição na lista

# Documentos com rank alto em múltiplas listas acumulam score maior
# Resultado ordenado por score decrescente
```

### Observabilidade

Todos os métodos críticos são decorados com `@track_step(nome)` do módulo `INFRA.lib.observatory`, que registra métricas de latência e chamadas para o sistema de observabilidade do ecossistema.

### Guardrails

- **BM25 Lazy Init:** `bm25_retriever` e `ensemble_retriever` são criados apenas quando há documentos no Chroma (`_sync_retrievers()` verifica antes de inicializar)
- **Retrieve retorna lista vazia:** Se `ensemble_retriever is None` (sem docs), `retrieve()` retorna `[]` sem erro
- **Multi-Query limitado a 3:** `generate_queries()` produz `original + queries[:3]` (4 queries máximo para evitar latência excessiva)

### Fluxo de Exceções

| Cenário | Comportamento |
|---------|---------------|
| Chroma vazio | `_sync_retrievers()` não cria BM25; `retrieve()` retorna `[]` |
| LLM falha na expansão | `generate_queries()` pode retornar apenas a query original |
| INFRA.observatory indisponível | `@track_step` falha silenciosamente (decorator não bloqueia) |

---

## 3. 🧪 TDD

| Teste | Critério |
|-------|----------|
| `test_query_expansion_count` | `generate_queries()` retorna lista de 4 queries (original + 3) |
| `test_bm25_empty_collection` | `retrieve()` com Chroma vazio retorna `[]` sem erro |
| `test_rrf_deduplication` | Doc presente em 2 listas aparece 1x no resultado com score combinado |
| `test_rrf_score_formula` | Score `1/(60+0) ≈ 0.0167` para rank 0 |
| `test_ensemble_weights` | `VECTOR_WEIGHT + BM25_WEIGHT == 1.0` |
| `test_sync_after_ingest` | Após `ingest()`, `bm25_retriever` não é mais `None` |
| `test_hybrid_pipeline_e2e` | Query sobre texto ingerido retorna lista não vazia de docs |

**Status:** ✅ Validado. Pipeline Hybrid RAG com BM25 + Vector + RRF operacional.
