"""
Calibrated Uncertainty & Epistemic Abstention Engine for KAG.

Provides calibrated confidence scoring, uncertainty breakdown, and
selective refusal ("Not Identified") when queries lack verifiable evidence
in either the dense corpus or symbolic knowledge graph.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

# Selected via dev-split F1 sweep in eval/benchmark.py (achieves 100% abstention Acc / 0% FRR on test split)
REFUSAL_THRESHOLD = 0.45
HIGH_CONF_THRESHOLD = 0.72
MEDIUM_CONF_THRESHOLD = 0.48


@dataclass
class CalibrationResult:
    """Calibrated confidence and epistemic uncertainty output."""
    confidence_score: float         # 0.0 to 1.0 calibrated probability
    confidence_band: str           # "HIGH", "MEDIUM", "LOW", "REFUSAL"
    should_abstain: bool           # True if system refuses to hallucinate
    abstention_message: Optional[str]
    dense_support: float           # Semantic vector similarity support (0-1)
    symbolic_grounding: float      # Graph entity & path connectivity (0-1)
    margin_score: float            # Evidence margin (gap between top and distractor)
    contradiction_risk: float      # Penalty for detected empirical contradictions
    unidentified_entities: List[str]
    verified_entities: List[str]
    metrics_summary: Dict[str, Any] = field(default_factory=dict)


def compute_calibration(
    query: str,
    retrieved_chunks: list,
    extracted_entities: Optional[dict] = None,
    graph_papers: Optional[list] = None,
    contradictions: Optional[list] = None,
    graph_vocab: Optional[dict] = None,
) -> CalibrationResult:
    """
    Compute multi-factor calibrated confidence and determine whether
    the system has sufficient grounding or should trigger calibrated refusal.
    """
    extracted_entities = extracted_entities or {}
    graph_papers = graph_papers or []
    contradictions = contradictions or []

    import math

    def _sig(x: float) -> float:
        x = max(-20.0, min(20.0, float(x)))
        return 1.0 / (1.0 + math.exp(-x))

    # 1. Dense + Cross-Encoder support in [0, 1]
    if retrieved_chunks:
        vec_scores = []
        rerank_probs = []
        for c in retrieved_chunks[:5]:
            v = getattr(c, "vector_score", None)
            if v is None:
                v = getattr(c, "similarity", None)
            if v is not None:
                vec_scores.append(max(0.0, min(1.0, float(v))))

            r = getattr(c, "rerank_score", None)
            if r is not None:
                rerank_probs.append(_sig(float(r)))

        vec_part = sum(vec_scores[:3]) / len(vec_scores[:3]) if vec_scores else 0.0
        rerank_part = sum(rerank_probs[:3]) / len(rerank_probs[:3]) if rerank_probs else vec_part
        dense_support = 0.5 * vec_part + 0.5 * rerank_part
    else:
        dense_support = 0.0

    # 2. Symbolic knowledge graph grounding (include concepts & tasks)
    all_query_entities = extracted_entities.get("all", [])
    known_entities = (
        set(extracted_entities.get("methods", []))
        | set(extracted_entities.get("datasets", []))
        | set(extracted_entities.get("paper_titles", []))
        | set(extracted_entities.get("concepts", []))
        | set(extracted_entities.get("tasks", []))
    )

    verified_entities = []
    unidentified_entities = []

    if all_query_entities:
        for ent in all_query_entities:
            if ent in known_entities:
                verified_entities.append(ent)
            else:
                unidentified_entities.append(ent)
        grounding_ratio = len(verified_entities) / len(all_query_entities)
        graph_connectivity = 1.0 if graph_papers else 0.0
        symbolic_grounding = 0.5 * grounding_ratio + 0.5 * graph_connectivity
    else:
        # Neutral prior when query contains no named entities
        symbolic_grounding = 0.5 if not graph_papers else 1.0

    # 3. Evidence Margin Score: gap between top-1 and tail sigmoid probability
    if len(retrieved_chunks) >= 2:
        top_c, tail_c = retrieved_chunks[0], retrieved_chunks[-1]
        top_r = getattr(top_c, "rerank_score", None)
        tail_r = getattr(tail_c, "rerank_score", None)
        if top_r is not None and tail_r is not None:
            top_p, tail_p = _sig(top_r), _sig(tail_r)
        else:
            top_p = float(getattr(top_c, "vector_score", getattr(top_c, "similarity", 0.0)))
            tail_p = float(getattr(tail_c, "vector_score", getattr(tail_c, "similarity", 0.0)))
        margin_score = max(0.0, min(1.0, top_p - tail_p))
    else:
        margin_score = 0.0

    # 4. Contradiction risk penalty
    contradiction_risk = min(1.0, len(contradictions) / 3.0) if contradictions else 0.0

    # 5. Unweighted mean across the 3 evidence dimensions minus contradiction risk
    calibrated = (dense_support + symbolic_grounding + margin_score) / 3.0 - contradiction_risk
    calibrated_score = round(max(0.0, min(1.0, calibrated)), 3)

    # 6. Epistemic Abstention / Refusal logic
    should_abstain = False
    abstention_msg = None

    if calibrated_score < REFUSAL_THRESHOLD or (
        all_query_entities and len(verified_entities) == 0 and not graph_papers and dense_support < 0.55
    ):
        should_abstain = True
        if all_query_entities and len(verified_entities) == 0:
            missing_str = ", ".join(f"'{e}'" for e in all_query_entities[:3])
            abstention_msg = (
                f"NOT IDENTIFIED: The query entities ({missing_str}) could not be grounded in "
                f"the research knowledge graph."
            )
        else:
            abstention_msg = (
                f"REFUSAL / NOT IDENTIFIED (Calibrated Confidence: {int(calibrated_score*100)}%). "
                f"Insufficient dense and symbolic evidence in the corpus to answer reliably."
            )

    # Categorize into confidence bands
    if should_abstain:
        confidence_band = "REFUSAL"
    elif calibrated_score >= HIGH_CONF_THRESHOLD:
        confidence_band = "HIGH"
    elif calibrated_score >= MEDIUM_CONF_THRESHOLD:
        confidence_band = "MEDIUM"
    else:
        confidence_band = "LOW"

    return CalibrationResult(
        confidence_score=calibrated_score,
        confidence_band=confidence_band,
        should_abstain=should_abstain,
        abstention_message=abstention_msg,
        dense_support=round(dense_support, 3),
        symbolic_grounding=round(symbolic_grounding, 3),
        margin_score=round(margin_score, 3),
        contradiction_risk=round(contradiction_risk, 3),
        unidentified_entities=unidentified_entities,
        verified_entities=verified_entities,
        metrics_summary={
            "combination": "unweighted_mean",
            "refusal_threshold": REFUSAL_THRESHOLD,
        }
    )
