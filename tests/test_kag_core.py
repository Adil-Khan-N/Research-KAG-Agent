"""
Unit and verification tests for Research-KAG-Agent core modules.
Run with: pytest tests/test_kag_core.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eval.ab_framework import ABResult, _determine_winner
from eval.benchmark import (
    BM25Index,
    _compute_calibration_metrics,
    _compute_ir_metrics,
    _diverse_16_plus_4_merge,
    _paired_comparison,
    stratified_split,
)
from retrieval.search import SearchResult
from eval.golden_dataset import GOLDEN_DATASET
from ingestion.chunker import chunk_text, count_tokens
from ingestion.fetch_papers import VISION_TRANSFORMER_PAPERS
from retrieval.calibration import compute_calibration
from retrieval.query_ner import extract_entities_from_query
from retrieval.symbolic_verifier import SymbolicGraphVerifier


def test_golden_dataset_integrity():
    assert len(GOLDEN_DATASET) == 60
    valid_ids = set(VISION_TRANSFORMER_PAPERS)
    counts = {}
    for item in GOLDEN_DATASET:
        t = item["type"]
        counts[t] = counts.get(t, 0) + 1
        assert item["question"].strip()
        assert item["ground_truth"].strip()
        if t == "out_of_corpus":
            assert item.get("should_abstain") is True
            assert item["arxiv_ids"] == []
        else:
            assert len(item["arxiv_ids"]) >= 1
            for aid in item["arxiv_ids"]:
                assert aid in valid_ids, f"Paper {aid} missing from VISION_TRANSFORMER_PAPERS"

    assert counts == {"factual": 15, "comparison": 15, "multi_hop": 20, "out_of_corpus": 10}


def test_stratified_split_is_disjoint_and_balanced():
    dev, test = stratified_split(GOLDEN_DATASET)
    assert len(dev) == 30
    assert len(test) == 30
    dev_qs = {q["question"] for q in dev}
    test_qs = {q["question"] for q in test}
    assert dev_qs.isdisjoint(test_qs)


def test_ir_metrics_exact_values():
    gold = {"A", "B"}
    retrieved = ["X", "A", "Y", "B", "Z"]
    m = _compute_ir_metrics(retrieved, gold)
    assert m["hit_at_5"] == 1.0
    assert m["recall_at_5"] == 1.0
    assert m["mrr"] == 0.5  # first hit at rank 2
    assert 0.0 < m["ndcg_at_10"] < 1.0


def test_symbolic_verifier_idf_and_hop_decay():
    verifier = SymbolicGraphVerifier()
    # Synthetic check: rare entity vs common hub entity
    rare_idf = verifier._idf_weight("Shifted Window Attention")
    hub_idf = verifier._idf_weight("ImageNet")
    assert rare_idf >= hub_idf

    s_1hop = verifier.compute_symbolic_path_score(
        "2103.14030",
        ["Shifted Window"],
        graph_papers=[{"arxiv_id": "2103.14030", "hops": 1, "matched_entities": ["Shifted Window"]}],
    )
    s_2hop = verifier.compute_symbolic_path_score(
        "2103.14030",
        ["Shifted Window"],
        graph_papers=[{"arxiv_id": "2103.14030", "hops": 2, "matched_entities": ["Shifted Window"]}],
    )
    assert 0.0 < s_2hop < s_1hop < 1.0


def test_calibration_uses_concepts_and_abstains_on_ungrounded():
    class DummyChunk:
        def __init__(self, vec, rerank):
            self.vector_score = vec
            self.rerank_score = rerank

    # Valid query with concept match (no false unidentified_entities)
    cal_ok = compute_calibration(
        query="How does self-supervised learning work in MAE?",
        retrieved_chunks=[DummyChunk(0.75, 2.5), DummyChunk(0.65, 1.0), DummyChunk(0.45, -1.0)],
        extracted_entities={
            "all": ["Masked Autoencoder", "self-supervised learning"],
            "methods": ["Masked Autoencoder"],
            "datasets": [],
            "concepts": ["self-supervised learning"],
            "tasks": [],
            "paper_titles": [],
        },
        graph_papers=[{"arxiv_id": "2111.06377"}],
    )
    assert cal_ok.unidentified_entities == []
    assert cal_ok.should_abstain is False
    assert 0.5 <= cal_ok.confidence_score <= 1.0

    # Out-of-corpus query with zero grounded entities and low similarity
    cal_refuse = compute_calibration(
        query="AlphaFold protein structure benchmark",
        retrieved_chunks=[DummyChunk(0.18, -5.0), DummyChunk(0.15, -6.0)],
        extracted_entities={"all": ["AlphaFold"], "methods": [], "datasets": [], "concepts": [], "tasks": [], "paper_titles": []},
        graph_papers=[],
    )
    assert cal_refuse.should_abstain is True
    assert cal_refuse.confidence_band == "REFUSAL"


def test_query_ner_matches_new_papers():
    ent = extract_entities_from_query("Compare ConvNeXt and CLIP on ImageNet")
    titles_lower = " ".join(ent["paper_titles"]).lower()
    assert "convnext" in titles_lower or "2020s" in titles_lower
    assert "language supervision" in titles_lower or "clip" in titles_lower


def test_ab_winner_has_no_graph_bias():
    v = ABResult("q", "ans", "high", 100, 3, 0, "vector_only", ["c1"])
    h = ABResult("q", "ans", "high", 100, 3, 5, "hybrid", ["c1"])
    winner, _ = _determine_winner(v, h)
    assert winner == "tie"


def test_chunk_text_respects_budget():
    text = ("Vision Transformers split images into patches. " * 40).strip()
    chunks = chunk_text(text, target_tokens=100, overlap_tokens=20, max_tokens=150)
    assert len(chunks) >= 2
    for ch in chunks:
        assert count_tokens(ch) <= 150


def test_bm25_and_diverse_control_and_stats():
    chunks = [
        {"chunk_id": "c1", "arxiv_id": "A", "title": "Paper A", "year": 2021, "section": "m", "text": "shifted window self attention swin transformer", "token_count": 6},
        {"chunk_id": "c2", "arxiv_id": "B", "title": "Paper B", "year": 2021, "section": "m", "text": "convolutional stem image classification", "token_count": 4},
    ]
    bm25 = BM25Index(chunks)
    res = bm25.search("shifted window swin", top_k=2)
    assert res and res[0].arxiv_id == "A"

    # Non-graph 16+4 diversity control should keep 16 anchors and pull novel papers from ranks 17+
    deep = [
        SearchResult(f"a{i}", "A", "Paper A", 2021, "s", "t", 5, 0.9 - i * 0.01)
        for i in range(18)
    ] + [
        SearchResult("b0", "B", "Paper B", 2021, "s", "t", 5, 0.50),
        SearchResult("c0", "C", "Paper C", 2021, "s", "t", 5, 0.45),
    ]
    diverse = _diverse_16_plus_4_merge(deep, top_k=20)
    aids = {r.arxiv_id for r in diverse}
    assert len(diverse) == 20
    assert {"A", "B", "C"}.issubset(aids)

    stats = _paired_comparison([1.0, 0.5, 0.5], [0.5, 0.5, 0.0], n_boot=200, n_perm=200)
    assert stats["n"] == 3
    assert len(stats["ci_95"]) == 2

    cal_m = _compute_calibration_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert cal_m["auroc"] == 1.0
    assert 0.0 <= cal_m["brier_score"] < 0.05
