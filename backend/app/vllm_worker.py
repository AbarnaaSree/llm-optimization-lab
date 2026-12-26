"""Run with the vLLM environment's python: -m app.vllm_worker continuous_batching"""
import argparse, json, os, signal, socket, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
from .benchmarking.stats import summarize
from .catalog import TECHNIQUES
from .worker import new_record, save, PROMPT

PORT = 8001
URL = f"http://127.0.0.1:{PORT}"

def command(model, tp):
    return [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model, "--host", "127.0.0.1", "--port", str(PORT),
            "--dtype", "half", "--max-model-len", "2048", "--gpu-memory-utilization", "0.8",
            "--tensor-parallel-size", str(tp), "--no-enable-prefix-caching"]

def parse_stream(lines):
    """Yield parsed events; fail on server errors or a stream that was cut off."""
    for line in lines:
        if not line.startswith("data:"): continue
        data = line[5:].strip()
        if data == "[DONE]": return
        event = json.loads(data)
        if "error" in event: raise RuntimeError(f"vLLM error: {event['error']}")
        yield event
    raise RuntimeError("Stream ended before [DONE]")

def request(model, tokens):
    start, first, count = time.perf_counter(), None, None
    body = {"model": model, "prompt": PROMPT, "max_tokens": tokens, "temperature": 0, "stream": True,
            "ignore_eos": True, "stream_options": {"include_usage": True}}
    with httpx.stream("POST", URL + "/v1/completions", json=body, timeout=300) as r:
        if r.status_code != 200: raise RuntimeError(f"HTTP {r.status_code}: {r.read()[:500]}")
        for event in parse_stream(r.iter_lines()):
            if first is None and event.get("choices"): first = time.perf_counter()
            if event.get("usage"): count = event["usage"]["completion_tokens"]
    total = time.perf_counter() - start
    if first is None or not count: raise RuntimeError("No tokens or usage in the response")
    return {"ttft_s": first - start, "total_s": total, "output_tokens": count}

def smi():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=30)
    return [[float(x) for x in row.split(",")] for row in out.strip().splitlines()]

def kv_usage(text):
    values = [float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith("vllm:kv_cache_usage_perc")]
    return max(values) if values else None

def level(model, concurrency, tokens, total_requests=32):
    kv, gpu = [], []
    with ThreadPoolExecutor(concurrency) as pool:
        start = time.perf_counter()
        futures = [pool.submit(request, model, tokens) for _ in range(total_requests)]
        while not all(f.done() for f in futures):
            try:  # a missed sample must not fail the benchmark
                value = kv_usage(httpx.get(URL + "/metrics", timeout=5).text)
                if value is not None: kv.append(value)
                gpu.append(smi())
            except (httpx.HTTPError, OSError, ValueError, subprocess.SubprocessError): pass
            time.sleep(.2)
        wall = time.perf_counter() - start
        samples = [f.result() for f in futures]
    m = summarize(samples)
    m.update(requests_per_s=total_requests / wall, tokens_per_s=sum(s["output_tokens"] for s in samples) / wall,
             peak_kv_cache_fraction=max(kv, default=None),
             gpu_memory_used_gb=max((sum(g[0] for g in s) for s in gpu), default=0) / 1024 or None,
             peak_gpu_util_pct=max((g[1] for s in gpu for g in s), default=None))
    return {**m, "raw": samples}

def wait_ready(server, seconds=900):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server.poll() is not None: raise RuntimeError(f"vLLM server exited with code {server.returncode}")
        try:
            if httpx.get(URL + "/health", timeout=5).status_code == 200: return
        except httpx.HTTPError: pass
        time.sleep(1)
    raise TimeoutError("vLLM server did not become ready")

def stop(server):
    """Kill the whole process group: vLLM starts child processes that hold GPU memory."""
    try:
        os.killpg(server.pid, signal.SIGTERM); server.wait(30)
    except (ProcessLookupError, subprocess.TimeoutExpired): pass
    try: os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    server.wait()

def port_busy():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("technique", choices=[k for k, v in TECHNIQUES.items() if v[1] == "vllm"])
    p.add_argument("--model"); p.add_argument("--out", default="results/raw"); p.add_argument("--tokens", type=int, default=128)
    a = p.parse_args(argv)
    model = a.model or TECHNIQUES[a.technique][2]
    tp = 2 if a.technique == "tensor_parallelism" else 1
    record = new_record(a.technique, model, {"prompt": PROMPT, "max_new_tokens": a.tokens, "requests": 32, "engine": "vllm", "tensor_parallel_size": tp})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    log_path = Path(a.out) / f"{a.technique}_{record['id']}.log"
    server = None
    def failed(name, exc):
        tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
        record["variants"].append({"name": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "log_tail": tail})
    with open(log_path, "w") as log:
        try:
            gpus = len(smi())
            if gpus < tp: raise RuntimeError(f"Needs {tp} GPUs, found {gpus}")
            if port_busy(): raise RuntimeError(f"Port {PORT} is in use; a previous server may still be running")
            record["config"]["command"] = command(model, tp)[1:]
            server = subprocess.Popen(command(model, tp), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            wait_ready(server)
            request(model, a.tokens)  # warm-up
            for c in (1, 2, 4, 8):
                try:
                    record["variants"].append({"name": f"concurrency_{c}", "status": "completed", "metrics": level(model, c, a.tokens), "details": {"concurrency": c}})
                except Exception as exc:
                    failed(f"concurrency_{c}", exc)
                save(record, a.out)
        except Exception as exc:
            failed("server", exc)
        finally:
            if server: stop(server)
    print(save(record, a.out), record["status"])
    for v in record["variants"]: print(v["name"], v["status"], v.get("error", ""))
    return int(record["status"] == "failed")

if __name__ == "__main__":
    sys.exit(main())
