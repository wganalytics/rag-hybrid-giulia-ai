# PRJ-07 — Hybrid RAG (Busca Densa + Esparsa + RAG-Fusion + Re-ranking)

Motor de busca de alta precisão: o 7º projeto de uma progressão de 8 técnicas de RAG, que combina recuperação híbrida (vetorial + BM25), expansão de consulta via RAG-Fusion com Reciprocal Rank Fusion e uma camada final de re-ranking por cross-encoder.

## Visão geral

Os projetos anteriores desta série (PRJ-01 a PRJ-06) exploram recuperação puramente vetorial — a pergunta e os documentos são convertidos em embeddings e comparados por similaridade semântica. Isso funciona bem para significado, mas tem um ponto cego conhecido: busca densa erra em termos exatos — siglas, códigos, nomes próprios, números de erro — porque o embedding tende a "diluir" tokens raros em favor do sentido geral da frase.

Este projeto ataca esse ponto cego combinando duas estratégias de recuperação que falham em lugares diferentes:

- **Busca densa (vetorial)** — ChromaDB com embeddings Ollama, boa em similaridade semântica.
- **Busca esparsa (léxica)** — BM25, boa em correspondência exata de termos.

As duas rodam em paralelo via `EnsembleRetriever` do LangChain, que pondera e mescla os dois rankings. Em cima disso, o projeto aplica **RAG-Fusion**: em vez de buscar só com a pergunta original, gera variações dela (mesma intenção, palavras diferentes) para cobrir mais formas de formular a mesma necessidade, busca para cada variação e funde todos os rankings resultantes com **Reciprocal Rank Fusion (RRF)** — um algoritmo que soma `1 / (k + posição)` para cada documento em cada lista, favorecendo quem aparece bem posicionado de forma consistente em várias buscas, não só quem vence em uma única.

Por fim, os documentos fundidos passam por um **Reranker** — um cross-encoder (`sentence-transformers`) que lê o par (pergunta, documento) inteiro de uma vez e produz um score de relevância mais preciso que qualquer método de embedding independente, escolhendo os N documentos finais que efetivamente vão para o contexto do LLM.

O resultado é um pipeline em camadas onde cada etapa corrige uma fraqueza da anterior: BM25 cobre o que o vetor perde, RAG-Fusion cobre o que uma única formulação de pergunta perde, e o reranker corrige a imprecisão de rankings baseados em similaridade de embedding.

## Funcionalidades

- Ingestão de texto livre via interface (adiciona documentos ao ChromaDB e re-sincroniza o índice BM25 automaticamente).
- Busca híbrida simples (vetor + BM25 ponderados) exibida lado a lado com o pipeline avançado.
- Pipeline avançado RAG-Fusion: geração de variações de pergunta → busca múltipla → fusão RRF → re-ranking por cross-encoder.
- Painel de métricas de performance (latência total e breakdown por etapa) via `MetricsTracker` do ecossistema.
- Seletor de motor de LLM multi-provider na própria interface, com teste ao vivo de cada provider antes de oferecê-lo.
- Diagnóstico de saúde dos providers que distingue "configurado" (tem chave e SDK) de "verificado" (respondeu a uma chamada real), com classificação do motivo de falha (sem crédito, chave inválida, limite de taxa, modelo inexistente, rede).

## Arquitetura

```mermaid
flowchart TD
    Q[Pergunta do usuário] --> FE[FusionEngine.generate_queries]
    FE -->|LLM gera 3 variações| QV["Pergunta original + 3 variações"]

    QV --> R1[HybridEngine.retrieve]

    subgraph R1[Busca híbrida por variação]
        direction LR
        VEC[Busca vetorial<br/>ChromaDB] 
        BM25[Busca por palavra-chave<br/>BM25Retriever]
        VEC --> ENS[EnsembleRetriever<br/>combina os dois rankings]
        BM25 --> ENS
    end

    R1 --> RRF[FusionEngine.reciprocal_rank_fusion<br/>RRF: score = Σ 1 / k+rank]
    RRF --> RR[Reranker<br/>cross-encoder ms-marco-MiniLM-L-6-v2]
    RR --> TOPN[Top-N documentos finais]
    TOPN --> GEN[Geração de resposta<br/>LLM via llm_factory]
```

A busca híbrida simples (`HybridEngine.retrieve`, coluna esquerda da UI) usa apenas a pergunta original. O pipeline avançado (`FusionEngine.hybrid_fusion_retrieve` + `Reranker.rerank`, coluna direita) é o que aplica fusão de múltiplas queries e re-ranking.

## Stack tecnológica

| Camada | Tecnologia |
|---|---|
| Orquestração de recuperação | LangChain (`langchain`, `langchain-community`) |
| Busca vetorial | ChromaDB (`langchain-chroma`) |
| Busca por palavra-chave | BM25 (`rank_bm25`, via `langchain_community.retrievers.BM25Retriever`) |
| Combinação densa+esparsa | `EnsembleRetriever` (`langchain.retrievers`) |
| Embeddings | Ollama (`langchain-ollama`, `OllamaEmbeddings`) |
| Re-ranking | Cross-encoder (`sentence-transformers`, modelo `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| LLM de geração/fusão | Multi-provider — Ollama, Google Gemini, xAI Grok, Groq Cloud (ver seção própria) |
| Interface | Streamlit |
| Observabilidade | `MetricsTracker` / `track_step` (`shared/infra/lib/observatory`, compartilhado no monorepo) |
| Testes | pytest, pytest-asyncio |

## Suporte multi-provider de LLM

O LLM usado para gerar as variações de pergunta do RAG-Fusion (e, no restante do ecossistema, para geração de resposta) não está mais amarrado a um único provider. `src/core/llm_factory.py` é o único ponto do projeto que sabe qual classe concreta de chat model instanciar — o resto do código pede um LLM e recebe um `BaseChatModel` pronto.

Providers suportados:

| Provider | Pacote | Variável de chave | Modelo padrão |
|---|---|---|---|
| `ollama` (padrão, local, sem custo) | `langchain-ollama` | — | `llama3.2:3b` |
| `gemini` (Google) | `langchain-google-genai` | `GEMINI_API_KEY` ou `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| `grok` (xAI) | `langchain-xai` | `XAI_API_KEY` | `grok-4-latest` |
| `groq` (Groq Cloud) | `langchain-groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |

Pontos de design relevantes:

- **Import preguiçoso por provider**: o SDK de cada provider só é importado dentro do builder correspondente. Um provider sem pacote instalado não derruba os outros.
- **`grok` (xAI) e `groq` (Groq Cloud) são deliberadamente mantidos separados** — nomes de uma letra de diferença, empresas diferentes, chaves diferentes. `GROQ_API_KEY` nunca é aceita como substituta de `XAI_API_KEY` e vice-versa; há teste de regressão especificamente para isso (`test_grok_e_groq_nao_se_misturam`).
- **"Configurado" não é "funcionando"**: ter chave e SDK presentes não garante que o provider responde — a conta pode estar sem crédito, a chave pode ter sido revogada. `describe_provider()` reporta o estado de configuração; `probe_provider()` faz uma chamada mínima real e classifica a falha (sem crédito, chave inválida, limite de taxa, modelo inexistente, rede) a partir do texto do erro devolvido pelo SDK.
- **Erros de infraestrutura não contaminam o diagnóstico do provider**: se o retriever ou o banco vetorial falharem, isso não é reportado como problema de LLM (`falha_e_do_provider` percorre a cadeia de causas da exceção e filtra módulos como `redis`, `chromadb`, `neo4j`).
- **Ollama é verificado sem gerar texto**: o probe consulta o daemon (`/api/tags`) para confirmar que está no ar e que o modelo pedido está instalado, em vez de carregar o modelo na memória só para testar a tela.
- Embeddings continuam fixos no Ollama independentemente do provider de LLM escolhido — trocar o modelo de embedding invalidaria o banco vetorial já indexado.
- O seletor de motor (`frontend/seletor_llm.py`) testa todos os providers uma vez por processo e só oferece na interface os que efetivamente responderam, com opção de revelar os indisponíveis e o motivo de cada falha.

## Estrutura de pastas

```
PRJ-07_Hybrid_RAG/
├── conftest.py                    # injeta a raiz do monorepo no sys.path (para shared.infra.lib)
├── requirements.txt
├── .env.template
├── frontend/
│   ├── app.py                     # interface Streamlit principal
│   └── seletor_llm.py             # seletor de provider/modelo compartilhado
├── src/
│   ├── api/                       # reservado (sem API própria neste projeto)
│   └── core/
│       ├── hybrid_retriever.py    # HybridEngine: ChromaDB + BM25 + EnsembleRetriever
│       ├── fusion_engine.py       # FusionEngine: geração de variações + RRF
│       ├── reranker.py            # Reranker: cross-encoder
│       └── llm_factory.py         # fábrica multi-provider de LLM
└── tests/
    ├── test_hybrid_rag.py         # HybridEngine, RRF, geração de queries
    ├── test_llm_factory.py        # resolução de provider/modelo, construção de clientes
    └── test_provider_health.py    # classificação de falhas, probe, diagnóstico
```

Este projeto não tem API própria — a interação acontece inteiramente pela interface Streamlit (`frontend/app.py`), que instancia `HybridEngine`, `FusionEngine` e `Reranker` diretamente.

## Como rodar

### Local (standalone)

Pré-requisitos: Python 3.10+, Ollama rodando localmente com os modelos de embedding e chat instalados.

```bash
cd dev/rag/PRJ-07_Hybrid_RAG
pip install -r requirements.txt
cp .env.template .env   # preencher conforme necessário — ver variáveis abaixo
streamlit run frontend/app.py
```

Variáveis de ambiente relevantes (lidas via `os.getenv` no código, `.env` na raiz do projeto):

| Variável | Uso |
|---|---|
| `OLLAMA_BASE_URL` / `OLLAMA_HOST` | endereço do daemon Ollama |
| `EMBEDDING_MODEL_NAME` | modelo de embedding (padrão `nomic-embed-text:latest`) |
| `CHROMA_PATH` | diretório de persistência do ChromaDB (padrão `data/vector_db`) |
| `COLLECTION_NAME` | coleção do ChromaDB (padrão `hybrid_rag_collection`) |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | pesos do `EnsembleRetriever` (padrão `0.5` / `0.5`) |
| `LLM_PROVIDER` | `ollama`, `gemini`, `grok` ou `groq` (padrão `ollama`) |
| `OLLAMA_MODEL_NAME` (ou `ENGINE_MODEL_NAME`, retrocompatível) | modelo Ollama para geração |
| `GEMINI_MODEL_NAME`, `GROK_MODEL_NAME`, `GROQ_MODEL_NAME` | modelo de cada provider cloud |
| `GEMINI_API_KEY` (ou `GOOGLE_API_KEY`), `XAI_API_KEY`, `GROQ_API_KEY` | chaves de API dos providers cloud |

### Via Docker (orquestrado pelo PRJ-09)

Este projeto não sobe standalone em container — ele faz parte da orquestração do PRJ-09 (`dev/rag/PRJ-09_Deploy_Cloud`), que monta a raiz do monorepo em `/app` dentro do container (o código não é copiado para a imagem) e injeta `PYTHONPATH=/app` para resolver o import de `shared.infra.lib.observatory`.

```bash
cd dev/rag/PRJ-09_Deploy_Cloud
docker compose up -d prj-07-ui
```

A UI fica disponível em `http://localhost:8507`. O Ollama roda no host, não em container — os serviços o alcançam via `host.docker.internal`.

## Testes

```bash
cd dev/rag/PRJ-07_Hybrid_RAG
pytest tests/ -q
```

50 testes passando, cobrindo três frentes:

- `test_hybrid_rag.py` — sincronização do `HybridEngine` com mocks de Chroma/BM25/Ensemble, corretude do algoritmo RRF e geração de variações de pergunta.
- `test_llm_factory.py` — resolução de provider e modelo (precedência argumento > `.env` > padrão), construção de cada cliente com mocks de SDK, e a separação estrita entre `grok` e `groq`.
- `test_provider_health.py` — classificação de categorias de falha a partir do texto do erro (incluindo casos ambíguos, como o 403 da xAI que é falta de crédito e não chave inválida), filtragem de erros de infraestrutura, e o probe do Ollama sem carregar modelo em memória.

## Bugs de dependência corrigidos nesta sessão

A reorganização estrutural do monorepo quebrou dois imports neste projeto. Ambos foram diagnosticados e corrigidos com o sistema já funcionando ponta a ponta (ingest + retrieve testados contra um trecho de texto real após as correções).

### 1. `EnsembleRetriever` importado de um pacote incompatível com o pin de dependências do ecossistema

`hybrid_retriever.py` importava:

```python
from langchain_classic.retrievers import EnsembleRetriever
```

`langchain_classic` pertence à linha 1.x do LangChain e exige `langchain-core >= 1.0`. O ecossistema fixa `langchain-core < 1.0` porque `langchain-neo4j` (usado no PRJ-06) ainda depende de `langchain_core.memory`, removido na linha 1.x. O resultado prático era `ModuleNotFoundError` ao importar o módulo — o pacote nem chegava a existir no ambiente.

Correção: `EnsembleRetriever` também existe, com a mesma interface, na linha 0.3.x:

```python
from langchain.retrievers import EnsembleRetriever
```

### 2. Caminho de import desatualizado após a reorganização do monorepo (`INFRA.lib` → `shared.infra.lib`)

`reranker.py`, `fusion_engine.py` e `hybrid_retriever.py` importavam:

```python
from INFRA.lib.observatory import MetricsTracker, track_step
```

Esse caminho existia antes de o módulo `observatory` ser movido para `shared/infra/lib/observatory.py`, na raiz do monorepo. Corrigido nos três arquivos para:

```python
from shared.infra.lib.observatory import MetricsTracker, track_step
```

Como esse módulo vive na raiz do monorepo e não dentro da pasta do projeto, a correção do import sozinha não bastava — dois ambientes diferentes precisavam saber encontrá-lo:

- **Em produção (Docker/PRJ-09)**: adicionado `PYTHONPATH: /app` ao bloco de ambiente do `docker-compose.yml` do PRJ-09, já que a raiz do monorepo é montada em `/app` dentro dos containers.
- **Em desenvolvimento local (fora do container)**: criado `conftest.py` neste projeto, que sobe a árvore de diretórios até achar `shared/infra/` e insere essa raiz no `sys.path` — assim `pytest` encontra o módulo sem exigir configuração manual de ambiente.

## Limitações conhecidas / decisões de engenharia

- **Pesos do `EnsembleRetriever` são fixos por variável de ambiente**, não ajustáveis dinamicamente por tipo de consulta — uma pergunta muito lexical (código de erro, sigla) e uma muito semântica usam a mesma ponderação vetor/BM25.
- **BM25 é reconstruído inteiro a cada ingestão** (`_sync_retrievers` recria o índice a partir de todos os documentos do Chroma). Funciona para o volume de teste deste projeto, mas não escala para bases grandes sem reindexação incremental.
- **Geração de variações de pergunta depende do LLM configurado**: se o provider escolhido estiver indisponível, a etapa de expansão de query falha antes de chegar à recuperação — não há fallback automático para outro provider dentro do `FusionEngine`.
- **`top_n` do reranker é fixo em 3** no código (`Reranker.rerank`), não exposto como parâmetro configurável na interface.
- **Sem API própria**: diferente de outros projetos da série, toda a interação passa pela camada Streamlit; não há endpoint HTTP reutilizável por outro serviço.
- **Embeddings imutáveis por design**: a fábrica multi-provider cobre apenas o LLM de geração/fusão — trocar o modelo de embedding exigiria reindexar todo o banco vetorial, então essa escolha permanece fixa no Ollama.
