"""One experiment per process: python -m app.worker kv_cache [--model ID] [--out DIR]"""
import argparse, json, sys, uuid
from datetime import datetime, timezone
from pathlib import Path
from .benchmarking import engine
from .catalog import TECHNIQUES
from .core import hardware

PROMPT = "Explain how a computer's memory hierarchy affects program speed."
# target -> draft. Tokenizers are compared at run time; unknown targets are refused.
DRAFTS = {"Qwen/Qwen2.5-1.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
          "HuggingFaceTB/SmolLM2-360M-Instruct": "HuggingFaceTB/SmolLM2-135M-Instruct"}
DEFINITIONS = {
    "ttft_s": "generate() call to first streamed token (tokenizing excluded)",
    "total_s": "whole generate() call", "tokens_per_s": "output tokens / total time, prefill included",
    "time_per_token_s": "(total - ttft) / (output tokens - 1)",
    "peak_gpu_gb": "torch peak allocated, weights included (Transformers only)",
    "gpu_memory_used_gb": "nvidia-smi, includes vLLM's reservation: not comparable with peak_gpu_gb"}

def plan(technique, model):
    """(variant name, load options, generate options)"""
    import torch
    gpu = torch.cuda.is_available()
    if technique == "kv_cache":
        return [("cache_on", {}, {"use_cache": True}), ("cache_off", {}, {"use_cache": False})]
    if technique == "quantization":
        names = ["fp32", "fp16", "int8", "nf4"] if gpu else ["fp32"]
        if gpu and torch.cuda.is_bf16_supported(): names.insert(2, "bf16")
        return [(p, {"precision": p}, {}) for p in names]
    if technique == "attention":
        names = ["eager", "sdpa"]
        if gpu and torch.cuda.get_device_capability()[0] >= 8: names.append("flash_attention_2")
        return [(a, {"attention": a}, {}) for a in names]
    if technique == "speculative":
        if model not in DRAFTS:
            raise ValueError(f"No compatible draft known for {model}. Supported targets: {', '.join(DRAFTS)}")
        return [("target_only", {}, {}), ("with_draft", {}, {"draft": DRAFTS[model]})]
    if technique == "sliding_window":
        load = {"precision": "nf4" if gpu else "auto"}
        return [("full_context" if w is None else f"window_{w}", {**load, "window": w}, {}) for w in (None, 1024, 256)]
    if technique == "moe":
        return [("moe_nf4" if gpu else "moe", {"precision": "nf4" if gpu else "auto"}, {})]
    return [("baseline", {}, {})]

def apply_window(model, tok, prompt, window, tokens):
    """Set a native window and prove it changes the output of this model."""
    import torch
    if not getattr(model.config, "sliding_window", None):
        raise RuntimeError("Model has no native sliding window")
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    length = ids.shape[1]
    full = length + tokens + 1
    if window is None:
        model.config.sliding_window = full
        return full
    if window >= length:
        raise RuntimeError(f"Prompt has {length} tokens: a window of {window} would change nothing")
    with torch.inference_mode():
        model.config.sliding_window = full
        reference = model(ids, use_cache=False).logits[0, -1]
        model.config.sliding_window = window
        limited = model(ids, use_cache=False).logits[0, -1]
    if torch.equal(reference, limited):
        raise RuntimeError("Changing sliding_window did not change attention in this model")
    return window

def router_stats(tok, model, prompt):
    import torch
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**enc, output_router_logits=True).router_logits
    k, n = model.config.num_experts_per_tok, model.config.num_experts
    picks = torch.cat([x.reshape(-1, n).topk(k).indices.flatten() for x in logits])
    return {"num_experts": n, "experts_per_token": k,
            "selections_per_expert": torch.bincount(picks, minlength=n).tolist()}

def run_variant(name, model_id, load_kw, gen, technique, prompt, tokens, repeats):
    load_kw, gen = dict(load_kw), dict(gen)
    windowed, window = "window" in load_kw, load_kw.pop("window", None)
    draft, calls = gen.pop("draft", None), []
    tok, model, load_s = engine.load(model_id, **load_kw)
    if windowed:
        prompt = (prompt + " ") * 150  # long enough to exceed the small windows
        window = apply_window(model, tok, prompt, window, tokens)
    if draft:
        draft_tok, assistant, _ = engine.load(draft)
        if draft_tok.get_vocab() != tok.get_vocab() or draft_tok.eos_token_id != tok.eos_token_id:
            raise RuntimeError(f"Tokenizers of {model_id} and {draft} differ")
        assistant.register_forward_hook(lambda *a: calls.append(1))
        gen["assistant_model"] = assistant
    metrics, text = engine.measure(tok, model, prompt, tokens, repeats, **gen)
    if draft and not calls:
        raise RuntimeError("The draft model was never called, so this was not speculative decoding")
    result = {"name": name, "status": "completed", "metrics": {"load_s": load_s, **metrics}, "output": text,
              "details": {"attention": model.config._attn_implementation, "draft": draft, "window": window,
                          "draft_forward_calls": len(calls) if draft else None,
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "footprint_gb": model.get_memory_footprint() / 1024**3}}
    if technique == "moe":
        result["details"].update(router_stats(tok, model, prompt))
    return result

def new_record(technique, model, config):
    hw = hardware.collect(); hw.pop("techniques")
    return {"id": uuid.uuid4().hex, "technique": technique, "model": model, "config": config,
            "definitions": DEFINITIONS, "started_at": datetime.now(timezone.utc).isoformat(),
            "hardware": hw, "variants": []}

def save(record, out):
    Path(out).mkdir(parents=True, exist_ok=True)
    done = [v["status"] == "completed" for v in record["variants"]]
    record["status"] = "completed" if done and all(done) else "partial" if any(done) else "failed"
    path = Path(out) / f"{record['technique']}_{record['id']}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    temp.replace(path)  # a dropped session never leaves half a file
    return path

def run(technique, model=None, out="results/raw", prompt=PROMPT, tokens=64, repeats=5):
    if technique not in TECHNIQUES or TECHNIQUES[technique][1] != "hf":
        raise ValueError(f"{technique} is not a Transformers experiment")
    model = model or TECHNIQUES[technique][2]
    record = new_record(technique, model, {"prompt": prompt, "max_new_tokens": tokens, "repeats": repeats, "warmup": 1})
    try:
        variants = plan(technique, model)
    except Exception as exc:
        variants = []
        record["variants"] = [{"name": "setup", "status": "failed", "error": f"{type(exc).__name__}: {exc}"}]
    save(record, out)
    reference = None
    for name, load_kw, gen in variants:
        try:
            result = run_variant(name, model, load_kw, gen, technique, prompt, tokens, repeats)
            reference = result["output"] if reference is None else reference
            result["details"]["output_matches_first_variant"] = result["output"] == reference
        except Exception as exc:  # includes CUDA out of memory
            result = {"name": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        record["variants"].append(result)
        engine.free()
        save(record, out)
    return save(record, out), record

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("technique"); p.add_argument("--model"); p.add_argument("--out", default="results/raw")
    p.add_argument("--prompt", default=PROMPT); p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=5)
    path, record = run(**vars(p.parse_args()))
    print(record["status"], path)
    for v in record["variants"]: print(v["name"], v["status"], v.get("error", ""))
    sys.exit(record["status"] == "failed")
