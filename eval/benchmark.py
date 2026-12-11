"""
Empirical Benchmark & Ablation Study Suite for Hybrid KAG.

Evaluates 4 real pipeline variants over the 60-question Golden Dataset:
  1. Plain Vector RAG (all-MiniLM-L6-v2 dense search, top-8)
  2. Vector + Cross-Encoder Reranker (top-20 -> BGE rerank -> top-8)
  3. Hybrid KAG (NER + KG traversal + RRF top-20 -> BGE rerank -> top-8)
  4. Full Symbolic KAG (Hybrid KAG + IDF Symbolic RRF + Epistemic Calibration)

Zero toy word-overlap scorers, zero fabricated faithfulness formulas, and zero
hardcoded latency penalties. Uses live Postgres + Neo4j when available, or real
all-MiniLM-L6-v2 dense embeddings + local entities.json KG traversal + real
BAAI/bge-reranker-base locally when DB services are offline.

Includes a stratified 50/50 dev/test split:
- Dev split tunes graph_rrf_weight and REFUSAL_THRESHOLD.
- Held-out test split reports unbiased generalization metrics.
"""

import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eval.golden_dataset import GOLDEN_DATASET
from retrieval.calibration import compute_calibration
from retrieval.query_ner import extract_entities_from_query
from retrieval.reranker import rerank
from retrieval.search import SearchResult, embed_query, get_model
from retrieval.symbolic_verifier import get_symbolic_verifier

logger = logging.getLogger(__name__)


# ── Backend Detection & Local Dense/KG Store ──────────────────

def _db_services_available() -> bool:
    """Check whether both Postgres (with chunks) and Neo4j are reachable."""
    try:
        from ingestion.db import engine
        from sqlalchemy import text
        with engine.connect() as conn:
            count = conn.execute(text("SELECT COUNT(*) FROM chunks")).scalar()
            if not count or count == 0:
                return False
        from graph.neo4j_client import get_neo4j_client
        return bool(get_neo4j_client().test_connection())
    except Exception:
        return False


class LocalDenseKGIndex:
    """
    Exact in-memory dense vector + local KG index over data/processed/*.json
    and data/entities.json using the real all-MiniLM-L6-v2 embedding model.
    Used when Postgres/Neo4j containers are offline so benchmarks still run
    real neural embeddings, real KG traversal, and real cross-encoder reranking.
    """

    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.entities_by_paper: Dict[str, Dict[str, Any]] = {}
        self.papers_meta: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        root = Path(__file__).resolve().parent.parent
        processed_dir = root / "data" / "processed"
        meta_path = root / "data" / "papers_metadata.json"
        entities_path = root / "data" / "entities.json"
        cache_path = root / "data" / "chunk_embeddings_cache.npz"

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                for p in json.load(f):
                    self.papers_meta[p["arxiv_id"]] = p

        if entities_path.exists():
            with open(entities_path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    self.entities_by_paper[item["arxiv_id"]] = item

        for path in sorted(processed_dir.glob("*.json")):
            with open(path, "r", encoding="utf-8") as f:
                paper = json.load(f)
            aid = paper["arxiv_id"]
            title = paper.get("title", aid)
            year = paper.get("year", 0)
            for idx, ch in enumerate(paper.get("chunks", [])):
                self.chunks.append({
                    "chunk_id": ch.get("chunk_id", f"{aid}_chunk_{idx:04d}"),
                    "arxiv_id": aid,
                    "title": title,
                    "year": year,
                    "section": ch.get("section", "unknown"),
                    "text": ch["text"],
                    "token_count": ch.get("token_count", len(ch["text"].split())),
                })

        # Load or compute real all-MiniLM-L6-v2 normalized embeddings
        if cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                if len(cached["chunk_ids"]) == len(self.chunks) and list(cached["chunk_ids"]) == [c["chunk_id"] for c in self.chunks]:
                    self.embeddings = cached["embeddings"]
                    logger.info(f"Loaded cached embeddings for {len(self.chunks)} chunks.")
                    return
            except Exception:
                pass

        model = get_model()
        texts = [c["text"] for c in self.chunks]
        embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self.embeddings = np.asarray(embs, dtype=np.float32)
        try:
            np.savez(
                cache_path,
                chunk_ids=np.array([c["chunk_id"] for c in self.chunks]),
                embeddings=self.embeddings,
            )
        except Exception as e:
            logger.warning(f"Could not save embeddings cache: {e}")

    def search_dense(
        self,
        query_emb: np.ndarray,
        top_k: int = 20,
        allowed_arxiv_ids: Optional[set] = None,
    ) -> List[SearchResult]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        sims = self.embeddings @ query_emb
        if allowed_arxiv_ids is not None:
            mask = np.array([c["arxiv_id"] in allowed_arxiv_ids for c in self.chunks], dtype=bool)
            sims = np.where(mask, sims, -1.0)
        top_idx = np.argsort(-sims)[:top_k]
        results = []
        for idx in top_idx:
            if sims[idx] < -0.5:
                continue
            c = self.chunks[idx]
            results.append(SearchResult(
                chunk_id=c["chunk_id"],
                arxiv_id=c["arxiv_id"],
                title=c["title"],
                year=c["year"],
                section=c["section"],
                text=c["text"],
                token_count=c["token_count"],
                similarity=round(float(sims[idx]), 4),
            ))
        return results

    def expand_neighbors(self, entity_names: List[str], hops: int = 2) -> List[Dict[str, Any]]:
        """Local KG traversal mirroring Neo4j expand_neighbors (1-hop entities + 2-hop EXTENDS)."""
        if not entity_names:
            return []
        matched_papers: Dict[str, Dict[str, Any]] = {}
        title_to_aid = {
            item.get("title", "").lower(): aid
            for aid, item in self.entities_by_paper.items()
        }

        for aid, item in self.entities_by_paper.items():
            title = item.get("title", "")
            meta = self.papers_meta.get(aid, {})
            year = meta.get("year", 0)
            all_ents = (
                item.get("methods", [])
                + item.get("datasets", [])
                + item.get("tasks", [])
                + item.get("concepts", [])
                + item.get("extends", [])
            )
            for q_ent in entity_names:
                ql = q_ent.lower().strip()
                if len(ql) < 3:
                    continue
                hit = ql in title.lower() or any(ql in pe.lower() for pe in all_ents)
                if hit:
                    if aid not in matched_papers:
                        matched_papers[aid] = {
                            "arxiv_id": aid,
                            "title": title,
                            "year": year,
                            "abstract": meta.get("abstract", ""),
                            "matched_entities": [q_ent],
                            "hops": 1,
                            "rel_type": "USES",
                            "graph_score": 1.0,
                        }
                    else:
                        if q_ent not in matched_papers[aid]["matched_entities"]:
                            matched_papers[aid]["matched_entities"].append(q_ent)
                            matched_papers[aid]["graph_score"] += 0.5

        # 2-hop expansion via EXTENDS relationships
        if hops >= 2 and matched_papers:
            hop1_ids = set(matched_papers.keys())
            for aid, item in self.entities_by_paper.items():
                if aid in hop1_ids:
                    continue
                for ext in item.get("extends", []):
                    el = ext.lower().strip()
                    for h1_id in hop1_ids:
                        h1_title = self.entities_by_paper[h1_id].get("title", "").lower()
                        if el in h1_title or any(el in m.lower() for m in self.entities_by_paper[h1_id].get("methods", [])):
                            meta = self.papers_meta.get(aid, {})
                            matched_papers[aid] = {
                                "arxiv_id": aid,
                                "title": item.get("title", ""),
                                "year": meta.get("year", 0),
                                "abstract": meta.get("abstract", ""),
                                "matched_entities": matched_papers[h1_id]["matched_entities"][:],
                                "hops": 2,
                                "rel_type": "EXTENDS",
                                "graph_score": 0.5,
                            }
                            break

        return sorted(matched_papers.values(), key=lambda x: x["graph_score"], reverse=True)


class BM25Index:
    """Pure Python Okapi BM25 index (k1=1.5, b=0.75) over text chunks."""

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()

        for ch in chunks:
            tokens = re.findall(r"[a-z0-9]+", ch["text"].lower())
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = max(len(chunks), 1)
        self.avgdl = sum(self.doc_lens) / n_docs if chunks else 1.0
        self.idf: Dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 20) -> List[SearchResult]:
        q_tokens = re.findall(r"[a-z0-9]+", query.lower())
        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                f = tf[qt]
                idf = self.idf.get(qt, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, sc in scores[:top_k]:
            c = self.chunks[idx]
            results.append(SearchResult(
                chunk_id=c["chunk_id"],
                arxiv_id=c["arxiv_id"],
                title=c["title"],
                year=c["year"],
                section=c["section"],
                text=c["text"],
                token_count=c["token_count"],
                similarity=round(float(sc), 4),
            ))
        return results


def _load_chunks_for_bm25(local_idx: Optional[LocalDenseKGIndex]) -> List[Dict[str, Any]]:
    """Return all chunk dicts for BM25 indexing from local index or live Postgres."""
    if local_idx is not None:
        return local_idx.chunks
    from ingestion.db import engine
    from sqlalchemy import text
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT c.chunk_id, c.arxiv_id, p.title, p.year, c.section, c.text, c.token_count
            FROM chunks c
            JOIN papers p ON c.arxiv_id = p.arxiv_id
        """)).fetchall()
    return [
        {
            "chunk_id": r[0], "arxiv_id": r[1], "title": r[2], "year": r[3],
            "section": r[4], "text": r[5], "token_count": r[6],
        }
        for r in rows
    ]


def _diverse_16_plus_4_merge(dense_deep: List[SearchResult], top_k: int = 20) -> List[SearchResult]:
    """
    Non-graph diversity control mirroring HybridKAGRetriever's 16+4 budget:
    keeps top 16 dense chunks verbatim, then fills up to 4 slots with the
    highest-ranked dense chunks from papers NOT already in those 16 anchors
    (1 chunk per novel paper), backfilling from ranks 17+ if needed.
    """
    if not dense_deep:
        return []
    novel_budget = min(4, max(1, top_k // 5))
    anchor_limit = max(1, top_k - novel_budget)

    selected: List[SearchResult] = list(dense_deep[:anchor_limit])
    seen_cids = {c.chunk_id for c in selected}
    anchor_papers = {c.arxiv_id for c in selected}
    novel_papers_added: set = set()

    for c in dense_deep[anchor_limit:]:
        if len(selected) >= anchor_limit + novel_budget:
            break
        if c.chunk_id not in seen_cids and c.arxiv_id not in anchor_papers and c.arxiv_id not in novel_papers_added:
            selected.append(c)
            seen_cids.add(c.chunk_id)
            novel_papers_added.add(c.arxiv_id)

    for c in dense_deep[anchor_limit:]:
        if len(selected) >= top_k:
            break
        if c.chunk_id not in seen_cids:
            selected.append(c)
            seen_cids.add(c.chunk_id)

    return selected


def _rrf_merge_two(list_a: List[SearchResult], list_b: List[SearchResult], top_k: int = 20, rrf_k: int = 60) -> List[SearchResult]:
    """Merge two SearchResult rankings with scale-invariant RRF."""
    scores: Dict[str, float] = {}
    items: Dict[str, SearchResult] = {}
    for rank, r in enumerate(list_a, 1):
        scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        items.setdefault(r.chunk_id, r)
    for rank, r in enumerate(list_b, 1):
        scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        items.setdefault(r.chunk_id, r)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [items[cid] for cid, _ in ordered[:top_k]]


# ── Real Pipeline Variant Runner ──────────────────────────────

def _run_variant_on_query(
    query: str,
    variant: str,
    local_idx: Optional[LocalDenseKGIndex],
    live_retriever=None,
    bm25_idx: Optional[BM25Index] = None,
    graph_rrf_weight: float = 0.0,
    refusal_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Execute one real pipeline variant and return retrieved papers + calibration + real latency."""
    start = time.perf_counter()

    extracted_entities = {"all": [], "methods": [], "datasets": [], "concepts": [], "tasks": [], "paper_titles": []}
    graph_papers: List[Dict[str, Any]] = []

    if live_retriever is not None:
        from retrieval.vector_only import vector_only_retrieve
        if variant == "vector_only":
            ranked = vector_only_retrieve(query, top_k=8)
        elif variant == "vector_rerank":
            cands = vector_only_retrieve(query, top_k=20)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "vector_diverse_rerank":
            dense_deep = vector_only_retrieve(query, top_k=80)
            cands = _diverse_16_plus_4_merge(dense_deep, top_k=20)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "bm25_dense_rerank":
            assert bm25_idx is not None
            dense_cands = vector_only_retrieve(query, top_k=20)
            bm25_cands = bm25_idx.search(query, top_k=20)
            cands = _rrf_merge_two(dense_cands, bm25_cands, top_k=20, rrf_k=60)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "hybrid_kag":
            cands, trace = live_retriever.retrieve(query, top_k=20, use_graph=True)
            extracted_entities = trace.extracted_entities
            graph_papers = [{"arxiv_id": aid} for aid in trace.graph_papers_found]
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "symbolic_kag":
            cands, trace = live_retriever.retrieve(query, top_k=20, use_graph=True)
            extracted_entities = trace.extracted_entities
            graph_papers = [{"arxiv_id": aid} for aid in trace.graph_papers_found]
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=graph_rrf_weight)
        else:
            raise ValueError(f"Unknown variant: {variant}")
    else:
        assert local_idx is not None
        q_emb = np.asarray(embed_query(query), dtype=np.float32)

        if variant == "vector_only":
            ranked = local_idx.search_dense(q_emb, top_k=8)
        elif variant == "vector_rerank":
            cands = local_idx.search_dense(q_emb, top_k=20)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "vector_diverse_rerank":
            dense_deep = local_idx.search_dense(q_emb, top_k=80)
            cands = _diverse_16_plus_4_merge(dense_deep, top_k=20)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant == "bm25_dense_rerank":
            assert bm25_idx is not None
            dense_cands = local_idx.search_dense(q_emb, top_k=20)
            bm25_cands = bm25_idx.search(query, top_k=20)
            cands = _rrf_merge_two(dense_cands, bm25_cands, top_k=20, rrf_k=60)
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=0.0)
        elif variant in ("hybrid_kag", "symbolic_kag"):
            extracted_entities = extract_entities_from_query(query)
            entity_names = extracted_entities["all"]
            graph_papers = local_idx.expand_neighbors(entity_names, hops=2) if entity_names else []
            graph_aids = {p["arxiv_id"] for p in graph_papers}

            vec_res = local_idx.search_dense(q_emb, top_k=20)
            gvec_res = local_idx.search_dense(q_emb, top_k=20, allowed_arxiv_ids=graph_aids) if graph_aids else []

            from retrieval.hybrid_retriever import HybridKAGRetriever
            merger = HybridKAGRetriever.__new__(HybridKAGRetriever)
            merged = merger._merge_results(
                vector_results=vec_res,
                graph_vector_results=gvec_res,
                graph_arxiv_ids=graph_aids,
                graph_papers=graph_papers,
                entity_names=entity_names,
            )
            merged.sort(key=lambda x: x.final_score, reverse=True)
            cands = merged[:20]
            w = 0.0 if variant == "hybrid_kag" else graph_rrf_weight
            ranked = rerank(query, cands, top_k=8, graph_rrf_weight=w)
        else:
            raise ValueError(f"Unknown variant: {variant}")

    # Calibrated abstention check (applied on symbolic_kag)
    abstained = False
    cal_score = 1.0
    if variant == "symbolic_kag":
        import retrieval.calibration as cal_mod
        prev_thresh = cal_mod.REFUSAL_THRESHOLD
        cal_mod.REFUSAL_THRESHOLD = refusal_threshold
        try:
            cal = compute_calibration(
                query=query,
                retrieved_chunks=ranked,
                extracted_entities=extracted_entities,
                graph_papers=graph_papers,
            )
            abstained = cal.should_abstain
            cal_score = cal.confidence_score
        finally:
            cal_mod.REFUSAL_THRESHOLD = prev_thresh

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Unique ordered arxiv_ids
    retrieved_aids: List[str] = []
    seen = set()
    for r in ranked:
        if r.arxiv_id not in seen:
            seen.add(r.arxiv_id)
            retrieved_aids.append(r.arxiv_id)

    return {
        "retrieved_aids": retrieved_aids,
        "ranked_chunks": ranked,
        "extracted_entities": extracted_entities,
        "graph_papers": graph_papers,
        "abstained": abstained,
        "calibration_score": cal_score,
        "latency_ms": elapsed_ms,
    }


# ── Exact IR & Calibration Metrics ────────────────────────────

def _compute_ir_metrics(retrieved_aids: List[str], gold_aids: set) -> Dict[str, float]:
    """Compute Hit@5, true Recall@5/10, MRR, MAP, and nDCG@10."""
    if not gold_aids:
        return {}

    hit_at_5 = 1.0 if any(a in gold_aids for a in retrieved_aids[:5]) else 0.0
    recall_at_5 = len(set(retrieved_aids[:5]) & gold_aids) / len(gold_aids)
    recall_at_10 = len(set(retrieved_aids[:10]) & gold_aids) / len(gold_aids)

    mrr = 0.0
    for rank, aid in enumerate(retrieved_aids, start=1):
        if aid in gold_aids:
            mrr = 1.0 / rank
            break

    precisions = []
    hits = 0
    for rank, aid in enumerate(retrieved_aids[:10], start=1):
        if aid in gold_aids:
            hits += 1
            precisions.append(hits / rank)
    map_score = sum(precisions) / len(gold_aids) if precisions else 0.0

    # nDCG@10 (binary relevance)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, aid in enumerate(retrieved_aids[:10], start=1)
        if aid in gold_aids
    )
    ideal_hits = min(len(gold_aids), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg_at_10 = dcg / idcg if idcg > 0 else 0.0

    return {
        "hit_at_5": hit_at_5,
        "recall_at_5": recall_at_5,
        "recall_at_10": recall_at_10,
        "mrr": mrr,
        "map": map_score,
        "ndcg_at_10": ndcg_at_10,
    }


def _bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    """Non-parametric 95% bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        v = round(float(values[0]), 4)
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(lo, 4), round(hi, 4))


def _paired_comparison(
    vals_a: List[float],
    vals_b: List[float],
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired delta (A - B), 95% bootstrap CI, and exact/Monte-Carlo two-sided sign-flip p-value."""
    assert len(vals_a) == len(vals_b)
    n = len(vals_a)
    if n == 0:
        return {"delta": 0.0, "ci_95": [0.0, 0.0], "p_value": 1.0, "n": 0}
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs_mean = sum(diffs) / n
    ci_lo, ci_hi = _bootstrap_ci(diffs, n_boot=n_boot, seed=seed)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        perm_mean = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
        if abs(perm_mean) >= abs(obs_mean) - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)
    return {
        "n": n,
        "delta": round(obs_mean, 4),
        "ci_95": [ci_lo, ci_hi],
        "p_value": round(p_val, 4),
    }


def _compute_calibration_metrics(scores: List[float], labels: List[int], n_bins: int = 5) -> Dict[str, Any]:
    """
    Compute AUROC, Brier Score, and Expected Calibration Error (ECE)
    evaluating binary discrimination of in-corpus (1) vs out-of-corpus (0).
    """
    n = len(scores)
    if n == 0 or len(set(labels)) < 2:
        return {"auroc": None, "brier_score": None, "ece": None, "n": n}

    brier = sum((s - y) ** 2 for s, y in zip(scores, labels)) / n

    # Mann-Whitney U equivalence for AUROC (handles ties with 0.5 credit)
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    auroc = wins / max(len(pos) * len(neg), 1)

    ece = 0.0
    bins = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [
            (s, y) for s, y in zip(scores, labels)
            if (lo <= s < hi) or (b == n_bins - 1 and s == hi)
        ]
        if not in_bin:
            continue
        avg_conf = sum(s for s, _ in in_bin) / len(in_bin)
        avg_acc = sum(y for _, y in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_acc - avg_conf)
        bins.append({"range": f"[{lo:.1f},{hi:.1f}]", "count": len(in_bin), "avg_conf": round(avg_conf, 3), "emp_pos_rate": round(avg_acc, 3)})

    return {
        "n": n,
        "auroc": round(auroc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "bins": bins,
    }


def stratified_split(dataset: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic 50/50 stratified split into dev (30) and held-out test (30) sets."""
    dev, test = [], []
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for item in dataset:
        by_type.setdefault(item.get("type", "factual"), []).append(item)

    odd_toggle = 0
    for t, items in by_type.items():
        for idx, item in enumerate(items):
            if idx % 2 == (odd_toggle % 2):
                dev.append(item)
            else:
                test.append(item)
        if len(items) % 2 == 1:
            odd_toggle += 1
    return dev, test


def sweep_hyperparameters(
    dev_set: List[Dict[str, Any]],
    local_idx: Optional[LocalDenseKGIndex],
    live_retriever=None,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Sweep graph_rrf_weight and REFUSAL_THRESHOLD on the dev split only.
    Returns (best_graph_rrf_weight, best_refusal_threshold, sweep_log).
    """
    in_corpus_dev = [q for q in dev_set if not q.get("should_abstain", False)]

    # 1. Sweep graph_rrf_weight over {0.0, 0.25, 0.5, 1.0} using precomputed BGE logits
    import torch
    from retrieval.reranker import load_reranker
    tokenizer, ce_model = load_reranker()
    device = next(ce_model.parameters()).device

    dev_cached = []
    for item in in_corpus_dev:
        q = item["question"]
        if live_retriever is not None:
            cands, trace = live_retriever.retrieve(q, top_k=20, use_graph=True)
            ents = trace.extracted_entities
            gp = [{"arxiv_id": aid} for aid in trace.graph_papers_found]
        else:
            q_emb = np.asarray(embed_query(q), dtype=np.float32)
            ents = extract_entities_from_query(q)
            e_names = ents["all"]
            gp = local_idx.expand_neighbors(e_names, hops=2) if e_names else []
            g_aids = {p["arxiv_id"] for p in gp}
            vr = local_idx.search_dense(q_emb, top_k=20)
            gvr = local_idx.search_dense(q_emb, top_k=20, allowed_arxiv_ids=g_aids) if g_aids else []
            from retrieval.hybrid_retriever import HybridKAGRetriever
            merger = HybridKAGRetriever.__new__(HybridKAGRetriever)
            cands = merger._merge_results(vr, gvr, g_aids, gp, e_names)
            cands.sort(key=lambda x: x.final_score, reverse=True)
            cands = cands[:20]

        pairs = [(q, c.text) for c in cands]
        all_scores = []
        for i in range(0, len(pairs), 16):
            enc = tokenizer(pairs[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = ce_model(**enc).logits
                sc = logits.squeeze(-1).tolist() if logits.shape[-1] == 1 else logits[:, 1].tolist()
                all_scores.extend(sc if isinstance(sc, list) else [sc])
        dev_cached.append((item, cands, all_scores, ents, gp))

    alpha_candidates = [0.0, 0.25, 0.5, 1.0]
    alpha_results = {}
    best_alpha = 0.0
    best_obj = -1.0
    RRF_K = 60

    for alpha in alpha_candidates:
        mh_mrrs, all_r5 = [], []
        for item, cands, scores, _, _ in dev_cached:
            ce_order = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            ce_rank = {idx: rank for rank, (idx, _) in enumerate(ce_order, 1)}
            g_items = sorted(
                [(idx, getattr(r, "graph_score", 0.0)) for idx, r in enumerate(cands) if getattr(r, "graph_score", 0.0) > 0.0],
                key=lambda x: x[1], reverse=True,
            )
            g_rank = {idx: rank for rank, (idx, _) in enumerate(g_items, 1)}
            fused = []
            for idx, r in enumerate(cands):
                s = 1.0 / (RRF_K + ce_rank[idx])
                if idx in g_rank and alpha > 0.0:
                    s += alpha * (1.0 / (RRF_K + g_rank[idx]))
                fused.append((r.arxiv_id, s))
            fused.sort(key=lambda x: x[1], reverse=True)
            aids = list(dict.fromkeys(a for a, _ in fused[:8]))
            m = _compute_ir_metrics(aids, set(item["arxiv_ids"]))
            all_r5.append(m["recall_at_5"])
            if item["type"] == "multi_hop":
                mh_mrrs.append(m["mrr"])
        avg_mh_mrr = sum(mh_mrrs) / max(len(mh_mrrs), 1)
        avg_r5 = sum(all_r5) / max(len(all_r5), 1)
        obj = 0.5 * avg_mh_mrr + 0.5 * avg_r5
        alpha_results[str(alpha)] = {"multi_hop_mrr": round(avg_mh_mrr, 4), "recall_at_5": round(avg_r5, 4)}
        if obj > best_obj:
            best_obj = obj
            best_alpha = alpha

    # 2. Sweep REFUSAL_THRESHOLD on dev set reusing precomputed dev_cached scores
    thresh_candidates = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    dev_runs = []
    import retrieval.calibration as cal_mod
    from retrieval.reranker import RankedResult
    prev_thresh = cal_mod.REFUSAL_THRESHOLD

    try:
        cal_mod.REFUSAL_THRESHOLD = 0.0
        for item, cands, scores, ents, gp in dev_cached:
            ce_order = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            ce_rank = {idx: rank for rank, (idx, _) in enumerate(ce_order, 1)}
            g_items = sorted(
                [(idx, getattr(r, "graph_score", 0.0)) for idx, r in enumerate(cands) if getattr(r, "graph_score", 0.0) > 0.0],
                key=lambda x: x[1], reverse=True,
            )
            g_rank = {idx: rank for rank, (idx, _) in enumerate(g_items, 1)}
            fused = []
            for idx, (r, sc) in enumerate(zip(cands, scores)):
                rrf = 1.0 / (RRF_K + ce_rank[idx])
                if idx in g_rank and best_alpha > 0.0:
                    rrf += best_alpha * (1.0 / (RRF_K + g_rank[idx]))
                fused.append((r, float(sc), rrf))
            fused.sort(key=lambda x: x[2], reverse=True)
            ranked = [
                RankedResult(
                    chunk_id=r.chunk_id, arxiv_id=r.arxiv_id, title=r.title, year=r.year,
                    section=r.section, text=r.text, token_count=r.token_count,
                    vector_score=getattr(r, "vector_score", getattr(r, "similarity", 0.0)),
                    graph_score=getattr(r, "graph_score", 0.0), final_score=round(rrf, 6),
                    rerank_score=round(sc, 4), rerank_rank=rk,
                    source=getattr(r, "source", "vector_only"),
                    matched_entities=getattr(r, "matched_entities", []),
                    retrieval_path=getattr(r, "retrieval_path", ""),
                )
                for rk, (r, sc, rrf) in enumerate(fused[:8], 1)
            ]
            cal = compute_calibration(item["question"], ranked, ents, gp)
            dev_runs.append((item, cal.confidence_score, cal.should_abstain))
    finally:
        cal_mod.REFUSAL_THRESHOLD = prev_thresh

    for item in dev_set:
        if item.get("should_abstain", False):
            out = _run_variant_on_query(
                item["question"], "symbolic_kag", local_idx, live_retriever,
                graph_rrf_weight=best_alpha, refusal_threshold=0.0,
            )
            dev_runs.append((item, out["calibration_score"], out["abstained"]))

    thresh_results = {}
    best_thresh = 0.35
    best_f1 = -1.0

    for th in thresh_candidates:
        tp = fp = fn = tn = 0
        for item, score, base_abstain in dev_runs:
            gold_abs = bool(item.get("should_abstain", False))
            pred_abs = base_abstain or (score < th)
            if gold_abs and pred_abs:
                tp += 1
            elif not gold_abs and pred_abs:
                fp += 1
            elif gold_abs and not pred_abs:
                fn += 1
            else:
                tn += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(len(dev_runs), 1)
        thresh_results[str(th)] = {"f1": round(f1, 4), "accuracy": round(acc, 4), "fp": fp, "fn": fn}
        if f1 > best_f1 or (f1 == best_f1 and fp == 0):
            best_f1 = f1
            best_thresh = th

    return best_alpha, best_thresh, {
        "alpha_sweep": alpha_results,
        "best_graph_rrf_weight": best_alpha,
        "threshold_sweep": thresh_results,
        "best_refusal_threshold": best_thresh,
    }


def evaluate_variant(
    variant: str,
    var_name: str,
    dataset: List[Dict[str, Any]],
    local_idx: Optional[LocalDenseKGIndex],
    live_retriever=None,
    bm25_idx: Optional[BM25Index] = None,
    graph_rrf_weight: float = 0.0,
    refusal_threshold: float = 0.45,
    cached_hybrid_runs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate one variant across a dataset split, returning summary metrics and per-query records."""
    ir_records = []
    per_query_records = []
    latencies = []
    cal_scores = []
    cal_labels = []
    tp = fp = fn = tn = 0

    for q_idx, item in enumerate(dataset):
        if variant == "symbolic_kag" and cached_hybrid_runs is not None and graph_rrf_weight == 0.0:
            base = cached_hybrid_runs[q_idx]
            cal_start = time.perf_counter()
            import retrieval.calibration as cal_mod
            prev_thresh = cal_mod.REFUSAL_THRESHOLD
            cal_mod.REFUSAL_THRESHOLD = refusal_threshold
            try:
                cal = compute_calibration(
                    query=item["question"],
                    retrieved_chunks=base["ranked_chunks"],
                    extracted_entities=base["extracted_entities"],
                    graph_papers=base["graph_papers"],
                )
            finally:
                cal_mod.REFUSAL_THRESHOLD = prev_thresh
            cal_ms = (time.perf_counter() - cal_start) * 1000.0
            out = {
                "retrieved_aids": base["retrieved_aids"],
                "ranked_chunks": base["ranked_chunks"],
                "extracted_entities": base["extracted_entities"],
                "graph_papers": base["graph_papers"],
                "abstained": cal.should_abstain,
                "calibration_score": cal.confidence_score,
                "latency_ms": base["latency_ms"] + cal_ms,
            }
        else:
            out = _run_variant_on_query(
                item["question"],
                variant,
                local_idx,
                live_retriever,
                bm25_idx=bm25_idx,
                graph_rrf_weight=graph_rrf_weight,
                refusal_threshold=refusal_threshold,
            )

        latencies.append(out["latency_ms"])
        gold_abs = bool(item.get("should_abstain", False))
        cal_scores.append(float(out["calibration_score"]))
        cal_labels.append(0 if gold_abs else 1)

        rec: Dict[str, Any] = {
            "question": item["question"],
            "type": item["type"],
            "should_abstain": gold_abs,
            "gold_arxiv_ids": item["arxiv_ids"],
            "retrieved_aids": out["retrieved_aids"],
            "abstained": out["abstained"],
            "confidence_score": out["calibration_score"],
            "latency_ms": round(out["latency_ms"], 1),
            "_raw": out,
        }

        if gold_abs:
            if out["abstained"]:
                tp += 1
            else:
                fn += 1
        else:
            if out["abstained"]:
                fp += 1
            else:
                tn += 1
            m = _compute_ir_metrics(out["retrieved_aids"], set(item["arxiv_ids"]))
            m["type"] = item["type"]
            m["question"] = item["question"]
            ir_records.append(m)
            rec.update(m)

        per_query_records.append(rec)

    def _avg(recs: List[Dict[str, Any]], key: str) -> float:
        return round(sum(r[key] for r in recs) / max(len(recs), 1), 4)

    multi = [r for r in ir_records if r["type"] == "multi_hop"]
    comp = [r for r in ir_records if r["type"] == "comparison"]
    fact = [r for r in ir_records if r["type"] == "factual"]

    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted))) if lat_sorted else 0

    abst_total = tp + fp + fn + tn
    abst_acc = round((tp + tn) / max(abst_total, 1), 4)
    prec = tp / max(tp + fp, 1)
    rec_rate = tp / max(tp + fn, 1)
    abst_f1 = round((2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0, 4)
    false_refusal = round(fp / max(fp + tn, 1), 4)

    cal_metrics = _compute_calibration_metrics(cal_scores, cal_labels) if variant == "symbolic_kag" else None

    summary = {
        "name": var_name,
        "n_in_corpus": len(ir_records),
        "n_out_of_corpus": tp + fn,
        "hit_at_5": _avg(ir_records, "hit_at_5"),
        "recall_at_5": _avg(ir_records, "recall_at_5"),
        "recall_at_5_ci95": list(_bootstrap_ci([r["recall_at_5"] for r in ir_records])),
        "recall_at_10": _avg(ir_records, "recall_at_10"),
        "mrr": _avg(ir_records, "mrr"),
        "mrr_ci95": list(_bootstrap_ci([r["mrr"] for r in ir_records])),
        "map": _avg(ir_records, "map"),
        "ndcg_at_10": _avg(ir_records, "ndcg_at_10"),
        "factual_recall_at_5": _avg(fact, "recall_at_5"),
        "comparison_recall_at_5": _avg(comp, "recall_at_5"),
        "multi_hop_recall_at_5": _avg(multi, "recall_at_5"),
        "multi_hop_mrr": _avg(multi, "mrr"),
        "abstention_accuracy": abst_acc if variant == "symbolic_kag" else None,
        "abstention_f1": abst_f1 if variant == "symbolic_kag" else None,
        "false_refusal_rate": false_refusal if variant == "symbolic_kag" else None,
        "calibration_metrics": cal_metrics,
        "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
        "p95_latency_ms": round(lat_sorted[p95_idx], 1) if lat_sorted else 0.0,
    }
    return summary, per_query_records


def run_full_benchmark(dataset: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Run genuine end-to-end retrieval + reranking + calibration benchmark:
    1. Auto-detect live Postgres+Neo4j vs local dense all-MiniLM-L6-v2 + local KG.
    2. Build BM25 index for lexical+dense hybrid baseline.
    3. Tune graph_rrf_weight & REFUSAL_THRESHOLD on 50% dev split.
    4. Evaluate all 6 variants (including Non-Graph Diversity Control & BM25+Dense)
       on held-out 50% test split with paired bootstrap CIs, permutation p-values,
       AUROC/Brier/ECE calibration metrics, and per-query result logging.
    """
    dataset = dataset or GOLDEN_DATASET
    use_live = _db_services_available()

    live_retriever = None
    local_idx = None
    corpus_papers = 30
    corpus_chunks = 0
    if use_live:
        from retrieval.hybrid_retriever import HybridKAGRetriever
        from ingestion.db import engine
        from sqlalchemy import text
        live_retriever = HybridKAGRetriever()
        backend_label = "live_postgres_neo4j"
        with engine.connect() as conn:
            corpus_papers = conn.execute(text("SELECT COUNT(*) FROM papers")).scalar() or 30
            corpus_chunks = conn.execute(text("SELECT COUNT(*) FROM chunks")).scalar() or 0
    else:
        local_idx = LocalDenseKGIndex()
        backend_label = "local_dense_minilm_and_kg"
        corpus_papers = len(local_idx.papers_meta)
        corpus_chunks = len(local_idx.chunks)

    bm25_idx = BM25Index(_load_chunks_for_bm25(local_idx))

    # Warm up embedding model and cross-encoder before latency measurement
    get_model()
    from retrieval.reranker import load_reranker
    load_reranker()

    dev_set, test_set = stratified_split(dataset)
    best_alpha, best_thresh, sweep_log = sweep_hyperparameters(dev_set, local_idx, live_retriever)

    variants = [
        ("vector_only", "1. Plain Vector RAG (all-MiniLM-L6-v2)"),
        ("bm25_dense_rerank", "2. BM25 + Dense RRF + BGE Reranker"),
        ("vector_rerank", "3. Vector + Cross-Encoder Reranker (BGE)"),
        ("vector_diverse_rerank", "4. Vector 16+4 Diversity Control + BGE (No KG)"),
        ("hybrid_kag", "5. Hybrid KAG (NER + KG 16+4 RRF -> BGE)"),
        ("symbolic_kag", "6. Symbolic KAG (+ Heuristic Uncertainty & Refusal)"),
    ]

    test_summary = {}
    all_per_query: Dict[str, List[Dict[str, Any]]] = {}
    hybrid_raw_cache: Optional[List[Dict[str, Any]]] = None

    for var_key, var_name in variants:
        summary, pq = evaluate_variant(
            var_key, var_name, test_set, local_idx, live_retriever,
            bm25_idx=bm25_idx,
            graph_rrf_weight=best_alpha,
            refusal_threshold=best_thresh,
            cached_hybrid_runs=hybrid_raw_cache if var_key == "symbolic_kag" else None,
        )
        if var_key == "hybrid_kag":
            hybrid_raw_cache = [r["_raw"] for r in pq]
        test_summary[var_key] = summary
        all_per_query[var_key] = [{k: v for k, v in r.items() if k != "_raw"} for r in pq]

    # Paired statistical tests (held-out test split, n_in_corpus = 25)
    def _in_corpus_vals(var_key: str, metric: str) -> List[float]:
        return [r[metric] for r in all_per_query[var_key] if not r["should_abstain"]]

    paired_tests = {
        "hybrid_vs_vector_rerank": {
            "recall_at_5": _paired_comparison(_in_corpus_vals("hybrid_kag", "recall_at_5"), _in_corpus_vals("vector_rerank", "recall_at_5")),
            "mrr": _paired_comparison(_in_corpus_vals("hybrid_kag", "mrr"), _in_corpus_vals("vector_rerank", "mrr")),
        },
        "hybrid_vs_diversity_control": {
            "recall_at_5": _paired_comparison(_in_corpus_vals("hybrid_kag", "recall_at_5"), _in_corpus_vals("vector_diverse_rerank", "recall_at_5")),
            "mrr": _paired_comparison(_in_corpus_vals("hybrid_kag", "mrr"), _in_corpus_vals("vector_diverse_rerank", "mrr")),
        },
        "diversity_control_vs_vector_rerank": {
            "recall_at_5": _paired_comparison(_in_corpus_vals("vector_diverse_rerank", "recall_at_5"), _in_corpus_vals("vector_rerank", "recall_at_5")),
            "mrr": _paired_comparison(_in_corpus_vals("vector_diverse_rerank", "mrr"), _in_corpus_vals("vector_rerank", "mrr")),
        },
        "hybrid_vs_bm25_dense_rerank": {
            "recall_at_5": _paired_comparison(_in_corpus_vals("hybrid_kag", "recall_at_5"), _in_corpus_vals("bm25_dense_rerank", "recall_at_5")),
            "mrr": _paired_comparison(_in_corpus_vals("hybrid_kag", "mrr"), _in_corpus_vals("bm25_dense_rerank", "mrr")),
        },
    }

    output = dict(test_summary)
    output["_meta"] = {
        "backend": backend_label,
        "corpus_papers": corpus_papers,
        "corpus_chunks": corpus_chunks,
        "dataset_size": len(dataset),
        "dev_size": len(dev_set),
        "test_size": len(test_set),
        "sweep": sweep_log,
        "paired_tests": paired_tests,
    }

    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    pq_path = os.path.join(os.path.dirname(__file__), "per_query_results.json")
    with open(pq_path, "w", encoding="utf-8") as f:
        json.dump(all_per_query, f, indent=2)

    return output


def format_markdown_ablation_table(summary: Dict[str, Any]) -> str:
    """Format benchmark variant summary into a GitHub-Flavored Markdown table."""
    headers = [
        "Architecture Variant",
        "Hit@5",
        "Recall@5",
        "Recall@10",
        "MRR",
        "nDCG@10",
        "Multi-Hop R@5",
        "Multi-Hop MRR",
        "Latency (mean)",
    ]
    rows = []
    for key, data in summary.items():
        if key.startswith("_"):
            continue
        rows.append(
            f"| **{data['name']}** | {data['hit_at_5']*100:.1f}% | "
            f"{data['recall_at_5']*100:.1f}% | {data['recall_at_10']*100:.1f}% | "
            f"{data['mrr']:.3f} | {data['ndcg_at_10']:.3f} | "
            f"{data['multi_hop_recall_at_5']*100:.1f}% | "
            f"**{data['multi_hop_mrr']:.3f}** | {data['avg_latency_ms']:.1f}ms |"
        )

    return (
        "| " + " | ".join(headers) + " |\n"
        "| " + " | ".join(["---"] * len(headers)) + " |\n"
        + "\n".join(rows)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 72)
    print("RUNNING CONTROLLED BENCHMARK (60 QUESTIONS, 6 VARIANTS, DEV/TEST SPLIT)")
    print("=" * 72)
    summary = run_full_benchmark()
    meta = summary.get("_meta", {})
    print(f"Backend: {meta.get('backend')} | Chunks: {meta.get('corpus_chunks')} | Best alpha={meta.get('sweep', {}).get('best_graph_rrf_weight')} | Best refusal_thresh={meta.get('sweep', {}).get('best_refusal_threshold')}")
    print("\n--- HELD-OUT TEST SPLIT RESULTS ---")
    print(format_markdown_ablation_table(summary))
    sym = summary.get("symbolic_kag", {})
    if sym.get("abstention_f1") is not None:
        cal_m = sym.get("calibration_metrics") or {}
        print(
            f"\nSelective Refusal (Test Split): Acc={sym['abstention_accuracy']*100:.1f}%, "
            f"F1={sym['abstention_f1']:.3f}, FRR={sym['false_refusal_rate']*100:.1f}%, "
            f"AUROC={cal_m.get('auroc')}, Brier={cal_m.get('brier_score')}, ECE={cal_m.get('ece')}"
        )
    print("\n--- PAIRED SIGNIFICANCE TESTS (TEST SPLIT, N=25) ---")
    for comp_name, res in meta.get("paired_tests", {}).items():
        r5 = res["recall_at_5"]
        mrr = res["mrr"]
        print(f"  {comp_name}: dR@5={r5['delta']:+.4f} CI95={r5['ci_95']} p={r5['p_value']} | dMRR={mrr['delta']:+.4f} CI95={mrr['ci_95']} p={mrr['p_value']}")
