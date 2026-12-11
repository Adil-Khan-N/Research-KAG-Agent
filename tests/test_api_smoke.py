"""
FastAPI endpoint smoke tests using TestClient (requires live Postgres & Neo4j).
Run with: pytest tests/test_api_smoke.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from api.main import app


client = TestClient(app)


def test_health_and_stats_endpoints():
    h = client.get("/health")
    assert h.status_code == 200
    h_data = h.json()
    assert h_data["postgres"] is True
    assert h_data["neo4j"] is True
    assert h_data["paper_count"] == 30
    assert h_data["chunk_count"] >= 2000

    s = client.get("/stats")
    assert s.status_code == 200
    s_data = s.json()
    assert s_data["postgres"]["papers"] == 30
    assert s_data["neo4j"]["nodes"]["Paper"] == 30


def test_benchmark_recommend_and_graph_explore():
    b = client.get("/benchmark")
    assert b.status_code == 200
    b_data = b.json()
    assert "vector_only" in b_data and "symbolic_kag" in b_data

    rec = client.get("/recommend?arxiv_id=2010.11929&top_k=3")
    assert rec.status_code == 200
    rec_data = rec.json()
    assert len(rec_data["recommendations"]) == 3

    ge = client.get("/graph-explore?entity=2103.14030&entity_type=paper")
    assert ge.status_code == 200
    ge_data = ge.json()
    assert len(ge_data["nodes"]) > 1
