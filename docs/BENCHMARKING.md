# Benchmarking method
Transformers: greedy, fixed output length, 1 warm-up, 5 measured runs, one request at a time.
vLLM: 1 warm-up, then 32 identical requests at concurrency 1, 2, 4, 8, prefix caching off.

| Metric | Definition |
|---|---|
| ttft_s | Call (or HTTP request) start to first streamed token. vLLM includes queueing and HTTP |
| total_s | Whole call or request |
| tokens_per_s | All output tokens / all time (vLLM: wall time of the level) |
| time_per_token_s | (total - ttft) / (tokens - 1), Transformers only |
| requests_per_s | Requests / time |
| p50_s / p95_s | Need 5 / 20 samples; blank otherwise |
| load_s | Load from the local download cache; affected by OS file caching |
| peak_gpu_gb | torch peak allocated, weights included |
| gpu_memory_used_gb | nvidia-smi for vLLM, includes its reservation. Not comparable with peak_gpu_gb |

Do not compare Transformers and vLLM numbers as if one technique caused the gap: the engines
and timing boundaries differ. In speculative decoding, tokens arrive in chunks, so ttft_s
can cover more than one token. Small differences on a shared Colab GPU are noise.
