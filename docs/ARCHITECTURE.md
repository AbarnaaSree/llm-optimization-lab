# Architecture (proposed)

    Streamlit dashboard
          | HTTP
    FastAPI  ---  SQLite (experiments, benchmark_results, models, experiment_logs)
          |                      ^
      job runner                 | import
          |                Colab result files (JSON)
      worker process, one per experiment
          |-- Transformers env: baseline, KV cache, quantization, attention,
          |                     speculative, sliding window, MoE
          `-- vLLM env: PagedAttention, continuous batching, tensor parallelism

Decisions:
- One process per experiment: exiting frees GPU memory, and a crash or OOM
  cannot take down the API.
- vLLM has its own virtual environment because it pins torch and transformers.
- The benchmark engine is shared and engine-independent (warm-up, repeats,
  percentiles, peak memory, versions recorded).
- Colab writes one JSON file per run to Google Drive, so a disconnect loses at
  most the current run. The dashboard imports the files and works offline.
- The benchmark engine comes with the baseline (Phase 2) so every
  result is measured the same way. Phase 6 improves comparisons.

## Fair-comparison caveats
- PagedAttention: vLLM versus Transformers differs in more than paging.
  Report it as an engine comparison, not an isolated PagedAttention gain.
- Continuous batching: compare against static batching as well as sequential.
- KV cache: use greedy decoding and a fixed output length in both runs.
- Sliding window: a model's native window is a different thing from truncation.
