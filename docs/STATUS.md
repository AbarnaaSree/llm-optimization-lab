# Status, 26 December 2026
"Tiny model" = real Transformers 5.24.1 code on CPU with random weights (PyTorch 2.15, not Colab's 2.14.1).
"Mocked" = our handling only. **Verified = a successful run of a pretrained model: none yet.**

| Technique | Implemented | Tested | Hardware block | Verified |
|---|---|---|---|---|
| Baseline | Yes | Tiny model | None | No |
| KV cache | Yes | Tiny model | None | No |
| Attention eager/SDPA | Yes | Tiny model | FlashAttention-2 blocked on T4 | No |
| Speculative decoding | Yes | Tiny model, draft calls checked | None | No |
| Sliding window | Yes | Tiny Mistral, output change checked | None; 4-bit path untested | No |
| Quantization | Yes | Not tested beyond shared loader | INT8/4-bit need GPU | No |
| MoE | Yes | Tiny OLMoE, router counts | 4-bit path untested | No |
| PagedAttention | Via vLLM | Mocked; source of 0.35.0 inspected | Needs Linux GPU | No |
| Continuous batching | Via vLLM | Mocked | Needs Linux GPU | No |
| Tensor parallelism | Command only | Mocked refusal | Blocked: one T4 | No |

PagedAttention and continuous batching run the same vLLM load test; they differ in which
metric you read (KV cache usage versus throughput by concurrency).
