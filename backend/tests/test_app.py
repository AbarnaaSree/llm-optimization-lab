"""No model is run: records here are synthetic test fixtures."""
import pytest
from fastapi.testclient import TestClient
from app import worker
from app.benchmarking.stats import percentile, summarize
from app.main import app

REC = {"id": "t1", "technique": "kv_cache", "model": "fake", "status": "completed", "started_at": "2026-01-01",
       "config": {}, "hardware": {}, "variants": [{"name": "a", "status": "completed", "metrics": {"total_s": 1.0}}]}

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "t.db"))
    return TestClient(app)

def test_stats():
    assert percentile([1, 2, 3, 4, 5], .5) == 3
    assert summarize([{"total_s": 1.0}])["p95_s"] is None

def test_import_export_delete(client):
    assert client.get("/results").json() == []
    assert client.post("/import", json=REC).status_code == 200
    assert "kv_cache" in client.get("/export.csv").text
    assert client.delete("/experiments/t1").status_code == 200
    assert client.delete("/experiments/t1").status_code == 404

def test_bad_input(client):
    assert client.post("/import", json={"id": "x"}).status_code == 422
    assert client.post("/experiments", json={"technique": "paged_attention"}).status_code == 400
    assert client.post("/experiments", json={"technique": "kv_cache", "model": "--x y"}).status_code == 422

def test_failed_variant_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "plan", lambda *a: [("v", {}, {})])
    def boom(*a): raise RuntimeError("out of memory")
    monkeypatch.setattr(worker, "run_variant", boom)
    _, record = worker.run("kv_cache", out=str(tmp_path))
    assert record["status"] == "failed" and "memory" in record["variants"][0]["error"]
