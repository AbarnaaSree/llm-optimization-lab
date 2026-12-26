"""Transformers measurement. torch is imported lazily so the dashboard does not need it."""
import gc, os, time
from .stats import summarize

class Timer:
    """generate() calls put() first with the prompt, then with each new token."""
    def __init__(self): self.times = []
    def put(self, tokens):
        tokens.cpu()  # waits for the GPU before the timestamp
        self.times.append(time.perf_counter())
    def end(self): pass

def fetch(model_id):
    """Download before timing, so load time never includes the network."""
    if not os.path.isdir(model_id):
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"])

def load(model_id, precision="auto", attention="sdpa"):
    import torch, transformers as tf
    gpu = torch.cuda.is_available()
    if precision == "auto":
        precision = "fp16" if gpu else "fp32"
    kw = {"attn_implementation": attention}
    if precision in ("int8", "nf4"):
        if not gpu: raise RuntimeError(f"{precision} needs a GPU here")
        kw["quantization_config"] = tf.BitsAndBytesConfig(load_in_8bit=True) if precision == "int8" else \
            tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        if precision == "bf16" and gpu and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support BF16")
    fetch(model_id)
    start = time.perf_counter()
    tok = tf.AutoTokenizer.from_pretrained(model_id)
    model = tf.AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if gpu and "device_map" not in kw: model.to("cuda")
    model.eval()
    if model.config._attn_implementation != attention:
        raise RuntimeError(f"Asked for {attention} attention, got {model.config._attn_implementation}")
    return tok, model, time.perf_counter() - start

def measure(tok, model, prompt, max_new_tokens=64, repeats=5, warmup=1, **gen):
    import torch
    gpu = torch.cuda.is_available()
    enc = tok(prompt, return_tensors="pt").to(model.device)
    n_in = enc.input_ids.shape[1]
    samples, text = [], ""
    for i in range(warmup + repeats):
        timer = Timer()
        if gpu:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,
                                 do_sample=False, streamer=timer, pad_token_id=tok.eos_token_id, **gen)
        if gpu: torch.cuda.synchronize()
        total = time.perf_counter() - start
        if i < warmup: continue
        n = out.shape[1] - n_in
        if n != max_new_tokens or len(timer.times) < 2:
            raise RuntimeError(f"Expected {max_new_tokens} streamed tokens, got {n}")
        ttft = timer.times[1] - start
        samples.append({"ttft_s": ttft, "total_s": total, "input_tokens": n_in, "output_tokens": n,
                        "tokens_per_s": n / total, "time_per_token_s": (total - ttft) / max(n - 1, 1),
                        
                        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024**3 if gpu else None})
        text = tok.decode(out[0, n_in:], skip_special_tokens=True)
    return {**summarize(samples), "raw": samples}, text

def free():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except ImportError: pass
