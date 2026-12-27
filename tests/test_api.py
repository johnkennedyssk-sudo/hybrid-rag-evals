from fastapi.testclient import TestClient

from src.api.app import create_app


def test_health_and_retrieve_rerank():
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["chunks_indexed"] >= 4

        resp = client.post(
            "/retrieve",
            json={"query": "What is the max retry timeout for webhook delivery?", "top_k": 3, "mode": "rerank"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "rerank"
        assert len(body["results"]) == 3
        assert body["results"][0]["doc_id"] == "webhooks_spec.md"
