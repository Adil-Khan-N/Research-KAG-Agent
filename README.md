# Comparative Evaluation of Hybrid Knowledge-Augmented Generation vs. Dense, Lexical & Diversity-Controlled RAG

> **Executive Summary (Mixed-Result Empirical Study):** Across **30 Vision Transformer & vision-language papers (2,053 chunks, 477-node / 598-edge Neo4j KG)** and a stratified 50/50 dev/test split over **60 queries** (`25` in-corpus + `5` out-of-corpus held-out test), adding 2-hop Knowledge Graph (KG) bridging yielded nominally higher **Recall@5 (`76.9%` vs. `72.6%` Dense+BGE, unadjusted $p = 0.247$)** and **Multi-Hop Recall@5 (`67.3%` vs. `61.5%`)**, **but degraded MRR (`0.725 vs. 0.830`, $\Delta = -0.105$, unadjusted $p = 0.0248$; not significant after 8-test Bonferroni correction)** and increased query latency ~200$\times$ over plain dense retrieval (`7.51 s` CPU vs. `35.4 ms`). A non-graph **16+4 per-paper diversity control** reproduced the Comparison Recall@5 gain (`68.8%`) without Neo4j ($p = 0.506$ vs. Hybrid KAG), and dev-split tuning rejected paper-level graph reranking (`graph_rrf_weight = 0.0`). On 5 out-of-corpus test queries, heuristic uncertainty gating achieved **5/5 abstentions** (`0/25` false refusals; `ECE = 0.2817`).

---

## 1. Research Questions & Problem Formulation

Standard bi-encoder RAG retrieves chunks independently, which can starve cross-paper synthesis queries when one dominant paper fills the top candidate slots. Conversely, injecting Knowledge Graph signals at small corpus scales risks replacing relevant chunks with off-topic graph hubs. This study systematically tests four questions:

1. **Does KG-guided 16+4 retrieval improve multi-hop/comparison recall over Vector + Cross-Encoder Reranking and BM25 + Dense RRF?**
2. **Control Attribution:** Is any observed gain caused by **Knowledge Graph structure**, or merely by **forced multi-paper diversity** inside the 20-chunk reranker window?
3. **Should paper-level symbolic graph ranks influence stage-2 cross-encoder chunk ordering?**
4. **Can heuristic confidence scoring separate in-corpus vs. out-of-corpus queries safely without over-refusing answerable questions?**

### Relationship to Existing Frameworks
- **vs. Microsoft GraphRAG:** GraphRAG builds hierarchical Leiden communities and entity-centric community summaries for global sensemaking over massive corpora. Here we evaluate **lightweight local subgraph bridging** (1–2 hop Neo4j entity/paper neighborhoods fused via RRF before chunk reranking) on focused technical literature where exact chunk provenance is required.
- **Naming Note:** "KAG" here denotes our *Hybrid Knowledge-Augmented Generation* pipeline; it is independent of Ant Group's OpenSPG/KAG framework.

---

## 2. System & Experimental Pipeline

```text
Offline Indexing (data/fetch_papers.py, ingestion/, graph/):
  30 arXiv PDFs ──► 2,053 Semantic Chunks (300 tok, 50 overlap, max 400; cl100k_base)
       ├──► all-MiniLM-L6-v2 (384-d) ──► PostgreSQL + pgvector (ivfflat.probes = 20)
       └──► LLM / Rule Entity Extraction ──► Neo4j KG (477 nodes, 598 edges)

Online Retrieval Variants (Top-20 Candidate Pool ──► BAAI/bge-reranker-base Top-8):
  1. Plain Vector RAG        : Top-8 all-MiniLM-L6-v2 dense cosine search
  2. BM25 + Dense RRF        : Okapi BM25 (k1=1.5, b=0.75) + Dense top-20 via RRF (k=60) ──► BGE
  3. Vector + BGE Reranker   : Dense top-20 ──► BGE cross-encoder top-8
  4. Vector 16+4 Diversity   : Dense top-16 anchors + 4 novel papers from dense top-80 (No KG) ──► BGE
  5. Hybrid KAG              : Query NER + 2-hop Neo4j + per-paper dedup + IDF RRF (16+4) ──► BGE
  6. Symbolic KAG            : Hybrid KAG + Heuristic Uncertainty Scoring & Selective Refusal
```

---

## 3. Scoring Formulations & Explicit Design Constants

Every heuristic parameter used across retrieval, fusion, and abstention is reported explicitly below:

1. **Corpus-IDF Symbolic Path Score ([retrieval/symbolic_verifier.py](retrieval/symbolic_verifier.py))**:
   $$\text{IDF}(e) = \frac{\ln\left(\frac{N + 1}{\text{df}(e) + 1}\right)}{\max(\ln(N + 1), 1.0)}, \quad r(p) = \sum_{e \in \mathcal{E}_p} \frac{\text{IDF}(e)}{\max(1, \text{hops})}, \quad S_{\text{path}}(p) = \frac{r(p)}{1 + r(p)} \in [0, 1)$$
2. **Stage-1 Candidate Merge ([retrieval/hybrid_retriever.py](retrieval/hybrid_retriever.py))**:
   Fuses global dense rank, graph-filtered per-paper vector rank (`ROW_NUMBER() OVER (PARTITION BY arxiv_id) = 1`), and $S_{\text{path}}(p)$ rank via **RRF (`RRF_K = 60`)**. An explicit **`16 + 4` slot allocation** (chosen heuristic: `80%` dense anchors + up to `min(4, max(1, top_k // 5))` unseen graph-discovered papers) prevents hub papers from flushing direct dense matches.
3. **Stage-2 Cross-Encoder Reranker ([retrieval/reranker.py](retrieval/reranker.py))**:
   Computes $S_{\text{rerank\_rrf}}(c) = \frac{1}{60 + r_{\text{CE}}(c)} + w_g \cdot \mathbb{I}(S_{\text{path}}(p) > 0) \cdot \frac{1}{60 + r_{\text{sym}}(c)}$. Runtime default **`graph_rrf_weight = 0.0`**, aligned to the dev-split sweep optimum.
4. **Heuristic Uncertainty & Selective Refusal ([retrieval/calibration.py](retrieval/calibration.py))**:
   Uses an **unweighted mean** of three `[0, 1]` heuristic signals minus empirical contradiction penalty (`len(contradictions) / 3.0`):
   - **Dense Support**: $0.5 \cdot \overline{\text{cos\_sim}_{1..3}} + 0.5 \cdot \overline{\sigma(\text{BGE\_logit}_{1..3})}$ (equal `0.5 / 0.5` chosen blend)
   - **Symbolic Grounding**: $0.5 \cdot \text{verified\_entity\_ratio} + 0.5 \cdot \mathbb{I}(|\text{graph\_papers}| > 0)$ (equal `0.5 / 0.5` chosen blend; neutral `0.5` when zero entities extracted)
   - **Evidence Margin**: $\max(0, \sigma(r_1) - \sigma(r_{\text{last}}))$
   - **Refusal Rule**: Abstains when confidence $< 0.45$ (**`REFUSAL_THRESHOLD = 0.45`**, tuned on the 30-query dev split), or when extracted query entities have 0 graph matches and dense support $< 0.55$.

---

## 4. Corpus, Knowledge Graph & Evaluation Protocol

- **Corpus:** 30 arXiv papers (2017–2022: Attention Is All You Need, DETR, ViT, DeiT/III, Swin V1/V2, CLIP, DINO, MAE, SimMIM, BEiT, ConvNeXt, Segmenter, CoAtNet, etc.), chunked into **2,053 chunks** in PostgreSQL `pgvector` (`ivfflat.probes = 20`).
- **Neo4j Knowledge Graph:** **477 nodes** (`Concept` 150, `Method` 127, `Author` 116, `Task` 39, `Paper` 30, `Dataset` 15) and **598 relationships** (`DISCUSSES` 166, `USES` 141, `AUTHORED_BY` 137, `ADDRESSES` 76, `EXTENDS` 49, `EVALUATES_ON` 29).
- **Benchmark Dataset ([eval/golden_dataset.py](eval/golden_dataset.py)):** 60 author-labeled questions with **paper-level (`arxiv_id`) relevance labels** (`15` factual, `15` comparison, `20` multi-hop, `10` out-of-corpus abstention), partitioned into a deterministic stratified **50/50 Dev (`30`) / Held-Out Test (`30`) split** (`n=7` factual, `n=8` comparison, `n=10` multi-hop, `n=5` abstention in test).
- **Statistical Testing ([eval/benchmark.py](eval/benchmark.py)):** Paired bootstrap 95% CIs (`n_boot = 2000`) and two-sided paired sign-flip permutation tests (`n_perm = 5000`); full per-query outputs are exported to [`eval/per_query_results.json`](eval/per_query_results.json).

---

## 5. Experimental Results (Held-Out Test Split, `N = 30`)

### A. Dev-Split Hyperparameter Sweep (`N = 30`)

| Parameter Swept | Candidates Tested | Selected Value | Dev Evidence |
| :--- | :--- | :--- | :--- |
| `graph_rrf_weight` ($w_g$) | `0.0, 0.25, 0.5, 1.0` | **`0.0`** (pure BGE) | `w_g=0.0` (`MH-MRR 0.550, R@5 62.5%`) outperformed `w_g=0.25–1.0` (`0.475–0.455 / 50.9%–43.9%`) |
| `REFUSAL_THRESHOLD` | `0.20 – 0.50` | **`0.45`** | Best dev Abstention F1 = `0.750` (Acc `93.3%`, `FP=0, FN=2`); `0.50` introduced `FP=1` |

### B. 6-Variant Retrieval & Control Comparison (`n_in_corpus = 25`, Live Postgres + Neo4j)

| Variant | Hit@5 | Recall@5 (95% CI) | MRR (95% CI) | nDCG@10 | Factual R@5 (`n=7`) | Comp. R@5 (`n=8`) | Multi-Hop R@5 (`n=10`) | Multi-Hop MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Plain Vector RAG** (`all-MiniLM-L6-v2`) | 96.0% | 72.7% `[61.7, 83.7]` | 0.744 `[.611, .871]` | 0.646 | 85.7% | **75.0%** | 61.8% | 0.933 | **35.4 ms** |
| **2. BM25 + Dense RRF + BGE** | 92.0% | 67.8% `[55.6, 80.1]` | 0.781 `[.651, .900]` | 0.670 | 85.7% | 62.5% | 59.5% | 0.875 | 7,491.2 ms |
| **3. Vector + BGE Reranker** | 96.0% | 72.6% `[60.7, 84.0]` | **0.830** `[.707, .943]` | **0.673** | **100.0%** | 62.5% | 61.5% | **1.000** | 7,894.9 ms |
| **4. Vector 16+4 Diversity Control (No KG)** | **100.0%** | 74.6% `[64.3, 85.3]` | 0.745 `[.605, .877]` | 0.631 | **100.0%** | 68.8% | 61.5% | 0.950 | 7,826.1 ms |
| **5. Hybrid KAG** (`NER + KG 16+4 -> BGE`) | **100.0%** | **76.9%** `[66.9, 86.3]` | 0.725 `[.597, .851]` | 0.638 | **100.0%** | 68.8% | **67.3%** | 0.900 | 7,506.6 ms |
| **6. Symbolic KAG** (`+ Refusal Gate`) | **100.0%** | **76.9%** `[66.9, 86.3]` | 0.725 `[.597, .851]` | 0.638 | **100.0%** | 68.8% | **67.3%** | 0.900 | 7,506.6 ms |

### C. Paired Significance Tests (`n = 25`, 5,000 Sign-Flip Permutations, Unadjusted $p$-values)

*Note: All $p$-values below are raw two-sided permutation tests across 8 comparisons (4 pairs $\times$ 2 metrics). Under a Bonferroni threshold of $\alpha = 0.05 / 8 = 0.00625$, none of the differences remain statistically significant at $n = 25$. Note also that `Recall@10` / `nDCG@10` evaluate top-8 outputs (`top_k=8` after retrieval/reranking), so `Recall@5 == Recall@10` (`76.9%`) whenever retrieved documents beyond rank 5 add no new gold papers.*

| Comparison | $\Delta$ Recall@5 (95% CI) | $p_{\text{R@5}}$ | $\Delta$ MRR (95% CI) | $p_{\text{MRR}}$ | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Hybrid KAG vs. Vector + BGE** | `+0.0433` `[0.000, +0.097]` | `0.2470` | **`-0.1053`** `[-0.185, -0.034]` | `0.0248` | Recall gain inconclusive; nominal MRR drop (unadjusted) |
| **Hybrid KAG vs. Diversity Control (No KG)** | `+0.0233` `[0.000, +0.060]` | `0.5061` | `-0.0200` `[-0.087, +0.030]` | `0.6169` | Graph vs. pure diversity difference is inconclusive at $n=25$ |
| **Diversity Control vs. Vector + BGE** | `+0.0200` `[0.000, +0.060]` | `1.0000` | `-0.0853` `[-0.175, -0.015]` | `0.0646` | Non-graph diversity explains Comparison gain & most of MRR loss |
| **Hybrid KAG vs. BM25 + Dense + BGE** | `+0.0913` `[+0.018, +0.189]` | `0.0660` | `-0.0567` `[-0.201, +0.081]` | `0.4643` | Borderline Recall@5 improvement over lexical+dense hybrid |

### D. Heuristic Uncertainty & Selective Refusal Metrics (`Symbolic KAG`, `N = 30` Test Split)

- **Selective Refusal (`n = 5` out-of-corpus, `n = 25` in-corpus):** Accuracy = **`100.0%`**, F1 = **`1.000`**, False Refusal Rate = **`0.0%`** (`5/5` out-of-corpus refused, `0/25` false refusals; wide uncertainty due to $n = 5$ negatives).
- **Rank Discrimination vs. Probability Calibration:** **AUROC = `1.000`** (`n = 5` negatives vs. `25` positives), **Brier Score = `0.1043`**, **ECE (5 bins) = `0.2817`** (bin `[0.2,0.4]`: `0.295` vs. `0.000`; bin `[0.6,0.8]`: `0.689` vs. `1.000`). The heuristic score separates this out-of-domain set cleanly, but raw values are under-confident relative to true empirical probabilities (`ECE=0.2817`), confirming it is an uncalibrated heuristic requiring isotonic/Platt scaling if true probabilities are needed.

---

## 6. Key Findings & Known Limitations

1. **Diversity Drives Comparison Gains; Graph Helps Multi-Hop Nominally Only:** Forcing 4 diverse papers (`Vector 16+4 Diversity Control`) achieved the exact same Comparison Recall@5 (`68.8%`) and Hit@5 (`100.0%`) as Hybrid KAG without Neo4j, while causing most of the MRR drop (`-0.085`). Only Multi-Hop Recall@5 favored KG bridging (`67.3%` vs. `61.5%`, $p=0.506$ overall).
2. **Negative Result on Stage-2 Graph Reranking:** Across all dev runs, $w_g > 0$ degraded both Multi-Hop MRR and Recall@5 because paper-level graph centrality promoted lower-relevance chunks (e.g., abstracts) over high-scoring cross-encoder matches.
3. **Threats to Validity & Unexecuted Components:**
   - **Sample Size & Ground Truth:** Test evaluation covers `N = 30` author-labeled queries (paper-level `arxiv_id` targets without external annotators); per-category differences correspond to 1–2 queries.
   - **Graph Extraction Noise:** No precision/recall audit was run over all 598 Neo4j edges; one verified substring artifact maps DeiT (`2012.12877`) `EXTENDS` to LeViT (`2104.01136`) via `"ConvNet"`.
   - **End-to-End Generation & Abstention Difficulty:** [`eval/ragas_eval.py`](eval/ragas_eval.py) and [`eval/chunking_comparison.py`](eval/chunking_comparison.py) are refactored in code and **were not executed** in this run (no live faithfulness / citation accuracy numbers are claimed). Additionally, the 5 held-out out-of-corpus queries test distinct out-of-domain models (`SAM`, `Whisper`, `GAT`, `InstructGPT`, etc.) rather than subtle in-domain false-premise or near-miss traps.
   - **Latency Bottleneck:** CPU `BAAI/bge-reranker-base` adds `~7.5 s` per query (`~212x` slower than plain bi-encoder `35.4 ms`).

---

## 7. Quick Start & Verification

### Infrastructure & Environment
Create `.env` (`GEMINI_API_KEY`, `POSTGRES_URL`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `API_URL`) and start services:

```bash
docker compose up -d postgres neo4j
pip install -r requirements.txt
python -m ingestion.schema && python -m ingestion.pipeline && python -m ingestion.embedder
python -m graph.schema && python -m graph.entity_extractor && python -m graph.graph_ingestion
```

### Run Backend API, Multi-Agent UI & Reproducible Tests

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/app.py
```

- **Unit & API Smoke Suite:** `pytest tests/ -v` ([tests/test_kag_core.py](tests/test_kag_core.py), [tests/test_api_smoke.py](tests/test_api_smoke.py)).
- **Reproduce Controlled Benchmark:** `python eval/benchmark.py` (writes [`eval/benchmark_results.json`](eval/benchmark_results.json) and [`eval/per_query_results.json`](eval/per_query_results.json)).

### Repository Map
`ingestion/` (arXiv PDF fetch, chunking, pgvector) · `graph/` (Neo4j schema, entity extraction, 2-hop Cypher) · `retrieval/` (`HybridKAGRetriever`, BGE reranker, IDF verifier, heuristic refusal, semantic cache, Gemini 2.5 generator) · `agents/` (5-node LangGraph review workflow: `planner -> paper_search -> summary -> graph -> writer`) · `api/` (FastAPI routes) · `frontend/` (Streamlit research & ablation dashboard) · `eval/` (controlled benchmark + datasets) · `tests/` (unit + API smoke tests).
