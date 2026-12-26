"""Mocked: checks our handling only. vLLM itself is not run."""
import json, subprocess, sys
import pytest
from app import vllm_worker as v

def test_stream_errors():
    assert list(v.parse_stream(['data: {"a": 1}', "", "data: [DONE]"])) == [{"a": 1}]
    with pytest.raises(RuntimeError, match="before"): list(v.parse_stream(['data: {"a": 1}']))
    with pytest.raises(RuntimeError, match="boom"): list(v.parse_stream(['data: {"error": "boom"}']))

def test_kv_metric():
    assert v.kv_usage('# HELP x\nvllm:kv_cache_usage_perc{engine="0"} 0.25\n') == .25
    assert v.kv_usage("other 1") is None

def test_dead_server_is_reported():
    p = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"]); p.wait()
    with pytest.raises(RuntimeError, match="code 3"): v.wait_ready(p, 5)

@pytest.mark.skipif(sys.platform == "win32", reason="vLLM runs on Linux only")
def test_stop_kills_server():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    v.stop(p); assert p.poll() is not None

def test_one_failed_level_keeps_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "smi", lambda: [[1.0, 1.0]])
    monkeypatch.setattr("app.core.hardware.collect", lambda: {"techniques": {}})
    monkeypatch.setattr(v, "port_busy", lambda: False)
    monkeypatch.setattr(v.subprocess, "Popen", lambda *a, **k: object())
    for name in ("wait_ready", "stop", "request"): monkeypatch.setattr(v, name, lambda *a: None)
    def level(model, c, tokens):
        if c == 4: raise RuntimeError("oom")
        return {"total_s": 1}
    monkeypatch.setattr(v, "level", level)
    assert v.main(["continuous_batching", "--out", str(tmp_path)]) == 0
    r = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert r["status"] == "partial" and [x["status"] for x in r["variants"]].count("completed") == 3

def test_tensor_parallel_needs_two_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "smi", lambda: [[1.0, 1.0]])
    assert v.main(["tensor_parallelism", "--out", str(tmp_path)]) == 1
