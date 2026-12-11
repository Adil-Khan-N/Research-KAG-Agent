"""
Symbolic Constraint & Knowledge Graph Verification Engine.

Enforces structural knowledge constraints on generation:
1. Traverses relational paths in the Knowledge Graph (Neo4j or local verified graph)
2. Injects symbolic boundary constraints into the prompt
3. Detects invalid / unverified relational claims (e.g. Paper X evaluated on Dataset Y when no such edge exists)
4. Enforces explicit 'Not Identified' / Refusal when symbolic support is zero
"""

import json
import math
import os
import re
import logging
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)


def _load_local_graph() -> List[Dict[str, Any]]:
    """Loads entities and relationships from data/entities.json."""
    entities_path = os.path.join(os.path.dirname(__file__), "..", "data", "entities.json")
    if os.path.exists(entities_path):
        try:
            with open(entities_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load local entities.json: {e}")
    return []


class SymbolicGraphVerifier:
    """
    Symbolic Knowledge Graph Verifier.
    Computes corpus-statistics-driven symbolic grounding scores (IDF * 1/hops)
    and enforces verified graph constraints on generation.
    """

    def __init__(self, neo4j_client=None):
        self.neo4j_client = neo4j_client
        self._local_graph = _load_local_graph()
        self._entity_df = self._compute_entity_df()

    def _compute_entity_df(self) -> Dict[str, int]:
        """Count how many papers in the corpus mention each entity."""
        df: Dict[str, int] = {}
        for item in self._local_graph:
            seen = set()
            for field in ("methods", "datasets", "tasks", "concepts", "extends"):
                for val in item.get(field, []):
                    key = val.lower().strip()
                    if key and key not in seen:
                        seen.add(key)
                        df[key] = df.get(key, 0) + 1
        return df

    def _idf_weight(self, entity: str) -> float:
        """Normalized IDF in (0, 1]: rare/specific entities outweigh hubs."""
        n_docs = max(len(self._local_graph), 1)
        ent_lower = entity.lower().strip()
        df = self._entity_df.get(ent_lower)
        if df is None:
            matches = [c for k, c in self._entity_df.items() if ent_lower in k or k in ent_lower]
            df = max(matches) if matches else 0
        return math.log((n_docs + 1) / (df + 1)) / max(math.log(n_docs + 1), 1.0)

    def compute_symbolic_path_score(
        self,
        paper_id: str,
        query_entities: List[str],
        graph_papers: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        """
        Compute bounded symbolic path score in [0, 1):
          raw = sum(idf(e) / hops)
          score = raw / (1 + raw)
        Uses Neo4j graph_papers when provided; falls back to local entities.json otherwise.
        """
        if not query_entities:
            return 0.0

        raw_score = 0.0
        if graph_papers is not None:
            for p in graph_papers:
                if p.get("arxiv_id") == paper_id:
                    hops = max(1, int(p.get("hops", 1)))
                    matched = p.get("matched_entities", [])
                    raw_score += sum(self._idf_weight(e) for e in matched) / hops
        else:
            for item in self._local_graph:
                if item.get("arxiv_id") == paper_id:
                    all_paper_ents = (
                        item.get("methods", [])
                        + item.get("datasets", [])
                        + item.get("tasks", [])
                        + item.get("concepts", [])
                        + item.get("extends", [])
                    )
                    for ent in query_entities:
                        ent_lower = ent.lower()
                        if any(ent_lower in pe.lower() for pe in all_paper_ents):
                            raw_score += self._idf_weight(ent)

        if raw_score <= 0.0:
            return 0.0
        return round(raw_score / (1.0 + raw_score), 4)

    def extract_symbolic_constraints(
        self,
        query: str,
        extracted_entities: Dict[str, Any],
        relevant_papers: List[str],
    ) -> Dict[str, Any]:
        """
        Extracts verified relational facts from the graph that constrain what
        the model is allowed to claim about the identified entities.
        """
        verified_triples = []
        forbidden_assumptions = []

        query_lower = query.lower()
        candidate_entities = extracted_entities.get("all", [])

        for item in self._local_graph:
            aid = item.get("arxiv_id")
            title = item.get("title", "")
            if aid in relevant_papers or any(e.lower() in title.lower() for e in candidate_entities):
                # Verified Methods
                for m in item.get("methods", []):
                    verified_triples.append({
                        "subject": title,
                        "predicate": "USES_METHOD",
                        "object": m,
                        "paper_id": aid
                    })
                # Verified Datasets
                for d in item.get("datasets", []):
                    verified_triples.append({
                        "subject": title,
                        "predicate": "EVALUATES_ON",
                        "object": d,
                        "paper_id": aid
                    })
                # Verified Extends Lineage
                for ext in item.get("extends", []):
                    verified_triples.append({
                        "subject": title,
                        "predicate": "EXTENDS",
                        "object": ext,
                        "paper_id": aid
                    })

        # Check for ungrounded entity pairings
        for ent in candidate_entities:
            grounded = any(
                ent.lower() in t["subject"].lower() or
                ent.lower() in t["object"].lower()
                for t in verified_triples
            )
            if not grounded:
                forbidden_assumptions.append(
                    f"Entity '{ent}' has no verified path in the knowledge graph. Do NOT assert unverified performance numbers."
                )

        return {
            "verified_triples": verified_triples[:15],
            "forbidden_assumptions": forbidden_assumptions,
            "has_graph_constraints": len(verified_triples) > 0,
        }

    def format_constraints_for_prompt(self, constraints: Dict[str, Any]) -> str:
        """Formats symbolic constraints as strict bounding instructions for the LLM."""
        if not constraints.get("has_graph_constraints"):
            return ""

        lines = [
            "\nSYMBOLIC KNOWLEDGE GRAPH CONSTRAINTS (Strict Grounding Rules):",
            "1. Verified Entity Relations in Graph:"
        ]
        for t in constraints["verified_triples"][:10]:
            lines.append(f"   • ({t['subject']}) -[:{t['predicate']}]-> ({t['object']}) [arxiv:{t['paper_id']}]")

        if constraints["forbidden_assumptions"]:
            lines.append("2. Unverified Constraints (Refusal Directive):")
            for f in constraints["forbidden_assumptions"][:3]:
                lines.append(f"   ⚠️ {f}")

        lines.append(
            "3. If asked about a relationship, metric, or dataset not attested above or in the cited chunks, "
            "you MUST state 'Not identified in the verified corpus' rather than extrapolating.\n"
        )
        return "\n".join(lines)


# Singleton instance
_verifier_instance = None

def get_symbolic_verifier() -> SymbolicGraphVerifier:
    global _verifier_instance
    if _verifier_instance is None:
        _verifier_instance = SymbolicGraphVerifier()
    return _verifier_instance
