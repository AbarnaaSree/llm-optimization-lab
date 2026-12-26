SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
# id: (name, engine, default model, how it works, limitation)
TECHNIQUES = {
 "baseline": ("Baseline inference", "hf", SMALL, "Greedy generation with a warm-up and repeats.", "Single request."),
 "kv_cache": ("KV Cache", "hf", SMALL, "Stores past attention keys and values so each step only computes the new token.", "Cache memory grows linearly with length."),
 "quantization": ("Quantization", "hf", QWEN, "Stores weights in fewer bits (FP16, INT8, NF4).", "Can change output; smaller is not always faster. INT8/4-bit need a GPU."),
 "attention": ("FlashAttention / backends", "hf", QWEN, "Compares eager, SDPA and FlashAttention-2 kernels.", "FlashAttention-2 needs compute capability 8.0+. SDPA is not FlashAttention-2."),
 "speculative": ("Speculative Decoding", "hf", "Qwen/Qwen2.5-1.5B-Instruct", "A small draft model proposes tokens and the target verifies them.", "Can be slower if drafts are often rejected. Acceptance rate is not recorded."),
 "sliding_window": ("Sliding Window Attention", "hf", "mistralai/Mistral-7B-Instruct-v0.1", "Each token attends to a recent window using the model's native mask (not prompt truncation).", "Needs a model with native support. Smaller windows may hurt quality."),
 "moe": ("Mixture of Experts", "hf", "allenai/OLMoE-1B-7B-0924-Instruct", "A router sends each token to a few expert networks.", "Large download. Run in 4-bit on a T4."),
 "paged_attention": ("PagedAttention", "vllm", QWEN, "vLLM stores the KV cache in fixed blocks, avoiding large contiguous allocations.", "Implemented by vLLM. Cache usage is observed, not isolated against non-paged serving."),
 "continuous_batching": ("Continuous Batching", "vllm", QWEN, "New requests join the running batch as others finish.", "Compared with one request at a time, not with static batching."),
 "tensor_parallelism": ("Tensor Parallelism", "vllm", QWEN, "Splits each layer's matrices across GPUs, which exchange partial results.", "Needs 2+ GPUs."),
}
