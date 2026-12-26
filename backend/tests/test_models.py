"""Real Transformers code on tiny RANDOM-weight models. Not evidence about any pretrained model."""
import pytest
torch = pytest.importorskip("torch"); tf = pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from app import worker

def build(path, cls, config, words=90, **extra):
    torch.manual_seed(len(str(path)))
    vocab = {"<unk>": 0, "<eos>": 1, **{f"w{i}": i + 2 for i in range(words)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tf.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", unk_token="<unk>").save_pretrained(path)
    cls(config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
               eos_token_id=1, bos_token_id=1, **extra)).save_pretrained(path)
    return str(path)

def llama(path, **kw): return build(path, tf.LlamaForCausalLM, tf.LlamaConfig, **kw)

def go(technique, model, tmp_path):
    return worker.run(technique, model, str(tmp_path / "out"), "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12", 8, 2)[1]

@pytest.mark.parametrize("technique", ["baseline", "kv_cache", "attention"])
def test_end_to_end(technique, tmp_path):
    r = go(technique, llama(tmp_path / "m"), tmp_path)
    assert r["status"] == "completed", r["variants"]
    assert all(0 < v["metrics"]["ttft_s"] <= v["metrics"]["total_s"] for v in r["variants"])

def test_speculative_calls_the_draft(tmp_path, monkeypatch):
    target, draft = llama(tmp_path / "t"), llama(tmp_path / "d")
    monkeypatch.setitem(worker.DRAFTS, target, draft)
    r = go("speculative", target, tmp_path)
    assert r["status"] == "completed", r["variants"]
    assert r["variants"][1]["details"]["draft_forward_calls"] > 0
    assert r["variants"][1]["details"]["output_matches_first_variant"]

def test_speculative_refuses_mismatched_tokenizer(tmp_path, monkeypatch):
    target, draft = llama(tmp_path / "t"), llama(tmp_path / "d", words=80)
    monkeypatch.setitem(worker.DRAFTS, target, draft)
    r = go("speculative", target, tmp_path)
    assert r["status"] == "partial" and "Tokenizers" in r["variants"][1]["error"]

def test_speculative_refuses_unknown_target(tmp_path):
    r = go("speculative", "some/model", tmp_path)
    assert r["status"] == "failed" and "No compatible draft" in r["variants"][0]["error"]

def test_window_changes_attention(tmp_path):
    m = build(tmp_path / "m", tf.MistralForCausalLM, tf.MistralConfig, sliding_window=4096,
              num_key_value_heads=2, max_position_embeddings=4096)
    tok, model, _ = worker.engine.load(m)
    assert worker.apply_window(model, tok, "w1 w2 w3 w4 " * 20, 8, 4) == 8
    with pytest.raises(RuntimeError, match="change nothing"):
        worker.apply_window(model, tok, "w1 w2", 8, 4)

def test_window_refused_without_native_support(tmp_path):
    tok, model, _ = worker.engine.load(llama(tmp_path / "m"))
    with pytest.raises(RuntimeError, match="no native"):
        worker.apply_window(model, tok, "w1 " * 20, 8, 4)

def test_window_ignored_by_model_is_refused(tmp_path):
    tok, model, _ = worker.engine.load(llama(tmp_path / "m"))
    model.config.sliding_window = 4096  # an attribute this architecture never reads
    with pytest.raises(RuntimeError, match="did not change"):
        worker.apply_window(model, tok, "w1 " * 20, 8, 4)

def test_moe_router_counts(tmp_path):
    m = build(tmp_path / "m", tf.OlmoeForCausalLM, tf.OlmoeConfig, num_experts=8, num_experts_per_tok=2)
    r = go("moe", m, tmp_path)
    assert r["status"] == "completed", r["variants"]
    assert sum(r["variants"][0]["details"]["selections_per_expert"]) == 12 * 2 * 2
