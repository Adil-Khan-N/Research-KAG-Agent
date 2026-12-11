"""
Compare fixed vs adaptive chunking using the same eval metrics.
Adds a third row to the RAGAS results table.
"""

import json
import time
import re
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)


def run_adaptive_pipeline_for_eval(
    question: str,
    top_k: int = 8,
) -> dict:
    """
    Run pipeline using adaptive chunks instead of fixed chunks.
    Uses HybridKAGRetriever but swaps the vector search to adaptive table.
    """
    from retrieval.adaptive_search import search_adaptive
    from retrieval.reranker import rerank
    from retrieval.generator import generate_answer
    from ingestion.db import engine

    try:
        # Use adaptive search
        results = search_adaptive(question, top_k=top_k * 2, engine=engine)

        ranked = rerank(question, results, top_k=top_k)
        contexts = [r.text for r in ranked]

        answer_obj = generate_answer(question, ranked, max_chunks=top_k)
        answer = answer_obj.answer
        answer = re.sub(r'\nCITATIONS:.*', '', answer, flags=re.DOTALL)
        answer = re.sub(r'\nCONFIDENCE:.*', '', answer, flags=re.DOTALL)
        answer = answer.strip()

        return {
            "question": question,
            "answer":   answer,
            "contexts": contexts if contexts else ["No context."],
        }

    except Exception as e:
        logger.error(f"Adaptive pipeline failed: {e}")
        return {
            "question": question,
            "answer":   "Error occurred.",
            "contexts": ["No context."],
        }


def compare_chunk_quality(
    dataset: list[dict] = None,
    top_k: int = 5,
) -> dict:
    """
    Compare fixed vs adaptive chunks using real IR metrics (Hit@5, Recall@5, MRR)
    over the golden dataset instead of comparing raw cosine similarity scores.
    """
    from eval.golden_dataset import GOLDEN_DATASET
    from eval.benchmark import _compute_ir_metrics
    from retrieval.search import search
    from retrieval.adaptive_search import search_adaptive
    from ingestion.db import engine

    dataset = [q for q in (dataset or GOLDEN_DATASET) if not q.get("should_abstain", False)]

    fixed_metrics, adaptive_metrics = [], []
    for item in dataset:
        q = item["question"]
        gold = set(item["arxiv_ids"])
        f_res = search(q, top_k=top_k * 2, engine=engine)
        a_res = search_adaptive(q, top_k=top_k * 2, engine=engine)

        f_aids = list(dict.fromkeys(r.arxiv_id for r in f_res))
        a_aids = list(dict.fromkeys(r.arxiv_id for r in a_res))

        fixed_metrics.append(_compute_ir_metrics(f_aids, gold))
        adaptive_metrics.append(_compute_ir_metrics(a_aids, gold))

    def _agg(recs, key):
        return round(sum(r[key] for r in recs) / max(len(recs), 1), 4)

    return {
        "n_queries": len(dataset),
        "fixed": {
            "hit_at_5": _agg(fixed_metrics, "hit_at_5"),
            "recall_at_5": _agg(fixed_metrics, "recall_at_5"),
            "mrr": _agg(fixed_metrics, "mrr"),
        },
        "adaptive": {
            "hit_at_5": _agg(adaptive_metrics, "hit_at_5"),
            "recall_at_5": _agg(adaptive_metrics, "recall_at_5"),
            "mrr": _agg(adaptive_metrics, "mrr"),
        },
    }


def update_ragas_results_with_adaptive(
    adaptive_scores: dict,
    output_path: str = "docs/ragas_results.md",
):
    """
    Add adaptive chunking row to existing RAGAS results markdown.
    """
    existing_path = Path(output_path)
    if not existing_path.exists():
        print(f"  No existing results at {output_path}")
        return

    with open(output_path) as f:
        content = f.read()

    # Add adaptive row to table
    new_row = (
        f"| Hybrid KAG + Adaptive Chunking "
        f"| {adaptive_scores.get('faithfulness', 0):.4f} "
        f"| {adaptive_scores.get('answer_relevancy', 0):.4f} "
        f"| {adaptive_scores.get('context_precision', 0):.4f} "
        f"| {adaptive_scores.get('context_recall', 0):.4f} "
        f"| {adaptive_scores.get('average', 0):.4f} |\n"
    )

    # Insert before the interpretation section
    if "## Interpretation" in content:
        content = content.replace(
            "## Interpretation",
            new_row + "\n## Interpretation",
        )
    else:
        content += "\n" + new_row

    # Add chunking analysis section
    content += f"""
## Adaptive Chunking Analysis

### Section-Aware Chunk Sizes

| Section | Target Tokens | Rationale |
|---|---|---|
| Abstract | 150 | Dense, self-contained sentences |
| Preamble | 100 | Title/author noise, keep small |
| Introduction | 200 | Narrative context |
| Methods | 300 | Technical detail, standard size |
| Results | 400 | Needs surrounding context for numbers |
| Discussion | 250 | Synthesis prose |

### Impact

- Context Precision: {adaptive_scores.get('context_precision', 0):.4f} 
  (fixed: see above)
- Context Recall: {adaptive_scores.get('context_recall', 0):.4f}
- Adaptive chunking {"improved" if adaptive_scores.get('average', 0) > 0 else "changed"} 
  average score by {adaptive_scores.get('improvement', 0):+.4f}

*Note: Results include ablation with negative/neutral outcomes — 
real research documents what doesn't work as well as what does.*
"""

    with open(output_path, "w") as f:
        f.write(content)

    print(f"  Updated {output_path} with adaptive chunking row")