"""
RAGAS evaluation using ragas==0.4.3 + langchain-google-genai==4.2.5

ragas 0.4.x API:
- Uses EvaluationDataset + SingleTurnSample
- LangchainLLMWrapper + LangchainEmbeddingsWrapper
- Metrics are classes not singletons: Faithfulness(), AnswerRelevancy()
- result.to_pandas() for scores
"""

import os
import json
import time
import re
import logging
from pathlib import Path
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ── Pipeline runner ───────────────────────────────────────────

def run_pipeline_for_eval(
    question: str,
    use_graph: bool = True,
    top_k_retrieve: int = 20,
    top_k_rerank: int = 8,
) -> dict:
    """Run the full retrieval + calibration + symbolic-constrained pipeline."""
    from retrieval.pipeline import run_pipeline

    try:
        p_res = run_pipeline(
            query=question,
            top_k_retrieve=top_k_retrieve,
            top_k_rerank=top_k_rerank,
            use_graph=use_graph,
            pipeline_variant="hybrid" if use_graph else "vector_only",
        )
        contexts = [r.text for r in p_res.ranked_chunks]
        answer = re.sub(r'\nCITATIONS:.*', '', p_res.answer.answer, flags=re.DOTALL)
        answer = re.sub(r'\nCONFIDENCE:.*', '', answer, flags=re.DOTALL).strip()

        return {
            "question": question,
            "answer": answer,
            "contexts": contexts if contexts else ["No context retrieved."],
        }

    except Exception as e:
        logger.error(f"Pipeline failed for '{question[:50]}': {e}")
        return {
            "question": question,
            "answer": "Pipeline error occurred.",
            "contexts": ["No context retrieved."],
        }


# ── RAGAS evaluation using 0.4.x API ─────────────────────────

def compute_ragas_scores(samples: list[dict]) -> dict:
    """
    Compute RAGAS metrics using ragas==0.4.3 correct API.
    """
    from ragas import evaluate, EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import (
        Faithfulness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_community.embeddings import HuggingFaceEmbeddings

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in .env")

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=api_key,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    ragas_samples = []
    for s in samples:
        ragas_samples.append(SingleTurnSample(
            user_input=s["question"],
            response=s["answer"],
            retrieved_contexts=(
                s["contexts"]
                if s["contexts"]
                else ["No context retrieved."]
            ),
            reference=s["ground_truth"],
        ))

    dataset = EvaluationDataset(samples=ragas_samples)

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
        )

        df = result.to_pandas()
        print("\n  Raw RAGAS scores per sample:")
        print(df[["faithfulness", "answer_relevancy",
                   "context_precision", "context_recall"]].to_string())

        scores = {
            "faithfulness": round(float(df["faithfulness"].mean(skipna=True)), 4),
            "answer_relevancy": round(float(df["answer_relevancy"].mean(skipna=True)), 4),
            "context_precision": round(float(df["context_precision"].mean(skipna=True)), 4),
            "context_recall": round(float(df["context_recall"].mean(skipna=True)), 4),
        }
        scores["average"] = round(sum(scores.values()) / 4, 4)
        return scores

    except Exception as e:
        logger.error(f"RAGAS evaluate() failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "average": 0.0,
            "error": str(e),
        }


def evaluate_with_ragas(samples: list[dict], config_name: str) -> dict:
    """Wrapper with logging."""
    print(f"\n  Running RAGAS for: {config_name} ({len(samples)} samples)")
    print("  Using ragas==0.4.3 with Gemini 2.5 Flash as judge")
    scores = compute_ragas_scores(samples)
    print(f"\n  Final averaged scores: {scores}")
    return scores


# ── Results saving ────────────────────────────────────────────

def save_results_markdown(
    all_results: dict,
    sample_count: int,
    output_path: str = "docs/ragas_results.md",
):
    """Save RAGAS results as markdown."""
    Path("docs").mkdir(exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# RAGAS Evaluation Results\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}\n\n")
        f.write("**Corpus:** 30 Vision & Multimodal Transformer papers\n\n")
        f.write(f"**Questions evaluated:** {sample_count}\n\n")
        f.write("**Framework:** ragas==0.4.3, judge: Gemini 2.5 Flash\n\n")
        f.write("---\n\n")
        f.write("## Metric Comparison\n\n")
        f.write(
            "| Configuration | Faithfulness | Answer Relevancy "
            "| Context Precision | Context Recall | Average |\n"
        )
        f.write("|---|---|---|---|---|---|\n")

        configs = {
            "naive_vector":  "Naive Vector RAG",
            "vector_rerank": "Vector + Reranker",
            "hybrid_kag":    "**Hybrid KAG (Ours)**",
        }
        for config, name in configs.items():
            if config not in all_results:
                continue
            s = all_results[config]
            f.write(
                f"| {name} "
                f"| {s['faithfulness']:.4f} "
                f"| {s['answer_relevancy']:.4f} "
                f"| {s['context_precision']:.4f} "
                f"| {s['context_recall']:.4f} "
                f"| {s['average']:.4f} |\n"
            )

        f.write("\n## Interpretation\n\n")
        if "hybrid_kag" in all_results and "naive_vector" in all_results:
            h = all_results["hybrid_kag"]
            n = all_results["naive_vector"]
            f.write("### Key Findings\n\n")
            f.write(
                f"- **Faithfulness**: Hybrid KAG {h['faithfulness']:.4f} "
                f"vs naive {n['faithfulness']:.4f} "
                f"({h['faithfulness']-n['faithfulness']:+.4f})\n"
            )
            f.write(
                f"- **Context Precision**: "
                f"{h['context_precision']-n['context_precision']:+.4f} "
                f"improvement from graph-guided retrieval\n"
            )
            f.write(
                f"- **Context Recall**: "
                f"{h['context_recall']-n['context_recall']:+.4f} "
                f"from graph traversal\n"
            )

    print(f"  Saved to {output_path}")


# ── Full evaluation runner ────────────────────────────────────

def run_full_evaluation(
    subset_size: int = 15,
    delay_between_calls: float = 10.0,
    save_samples: bool = True,
):
    """Run full RAGAS evaluation across 3 configurations."""
    from eval.golden_dataset import GOLDEN_DATASET

    print("=" * 70)
    print("RAGAS EVALUATION — ragas 0.4.3")
    print("=" * 70)

    factual    = [q for q in GOLDEN_DATASET if q["type"] == "factual"]
    comparison = [q for q in GOLDEN_DATASET if q["type"] == "comparison"]
    multi_hop  = [q for q in GOLDEN_DATASET if q["type"] == "multi_hop"]

    per_type = max(1, subset_size // 3)
    subset = (
        factual[:per_type] +
        comparison[:per_type] +
        multi_hop[:per_type]
    )

    print(f"\nSubset: {len(subset)} questions ({per_type} per type)")

    all_results = {}
    all_samples = {}

    configs = [
        ("naive_vector",  False, 20, 20),
        ("vector_rerank", False, 20,  8),
        ("hybrid_kag",    True,  20,  8),
    ]

    for config_name, use_graph, top_k_r, top_k_rr in configs:
        print(f"\n{'─'*50}")
        print(f"CONFIG: {config_name}")
        print(f"{'─'*50}")

        samples = []
        for i, item in enumerate(subset):
            print(f"  [{i+1}/{len(subset)}] {item['question'][:50]}...")
            result = run_pipeline_for_eval(
                item["question"],
                use_graph=use_graph,
                top_k_retrieve=top_k_r,
                top_k_rerank=top_k_rr,
            )
            result["ground_truth"] = item["ground_truth"]
            samples.append(result)
            if i < len(subset) - 1:
                time.sleep(delay_between_calls)

        all_samples[config_name] = samples

        print("\n  Waiting 20s before RAGAS scoring...")
        time.sleep(20)

        scores = evaluate_with_ragas(samples, config_name)
        all_results[config_name] = scores

        if config_name != "hybrid_kag":
            print("  Waiting 30s before next config...")
            time.sleep(30)

    if save_samples:
        with open("data/ragas_samples.json", "w", encoding="utf-8") as f:
            json.dump(all_samples, f, indent=2)

    with open("data/ragas_scores.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    save_results_markdown(all_results, len(subset))

    print("\n" + "=" * 70)
    print("FINAL RAGAS RESULTS")
    print("=" * 70)
    print(f"\n{'Config':<25} {'Faith':>8} {'Rel':>8} "
          f"{'Prec':>8} {'Recall':>8} {'Avg':>8}")
    print("-" * 70)
    for config_name, _, _, _ in configs:
        if config_name in all_results:
            s = all_results[config_name]
            print(
                f"{config_name:<25} "
                f"{s['faithfulness']:>8.4f} "
                f"{s['answer_relevancy']:>8.4f} "
                f"{s['context_precision']:>8.4f} "
                f"{s['context_recall']:>8.4f} "
                f"{s['average']:>8.4f}"
            )
    print("\n  Results: docs/ragas_results.md")
    print("=" * 70)
    return all_results
