"""Independent step-two verification; no gradients, updates, or generated predictions."""
import json, time
from pathlib import Path
import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from smoke_functiongemma_m22 import ROOT, MODEL, TOOLS, FIX, digest, save, finite, freeze_lora_only
RUN = ROOT / "runs/functiongemma-m22"
CP = RUN / "smoke/step-02"
OUT = RUN / "step2-independent-verification.json"

def main():
    assert not OUT.exists(), "Never repeat completed verification"
    start = time.monotonic()
    before = digest(MODEL / "model.safetensors")
    assert before == "af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b"
    mx.set_memory_limit(12 * 1024**3)
    base, tok = load(str(MODEL), lazy=False, trust_remote_code=False, tokenizer_config={"local_files_only": True})
    base_params = dict(tree_flatten(base.parameters()))
    assert len(base_params) == 236 and sum(v.size for v in base_params.values()) == 268098176
    assert {str(v.dtype) for v in base_params.values()} == {"mlx.core.bfloat16"}
    lengths = []
    for text, name, args in FIX:
        messages = [{"role":"developer", "content":"You are a model that can do function calling with the following functions"}, {"role":"user", "content":text}]
        answer = {"role":"assistant", "tool_calls":[{"type":"function", "function":{"name":name,"arguments":args}}]}
        prompt = tok.apply_chat_template(messages, tools=TOOLS, tokenize=True, return_dict=False, add_generation_prompt=True)
        full = tok.apply_chat_template(messages+[answer], tools=TOOLS, tokenize=True, return_dict=False)
        assert full[:len(prompt)] == prompt and len(full) > len(prompt)
        completion = tok.decode(full[len(prompt):], skip_special_tokens=False)
        assert "<start_function_call>" in completion and "<end_function_call>" in completion
        assert name in completion and all(value in completion for value in args.values())
        lengths.append({"prompt":len(prompt), "full":len(full), "supervised":len(full)-len(prompt)})
        if len(lengths) == 1:
            probe = mx.array([prompt], dtype=mx.int32); probe_ids = prompt
    base_logits = base(probe)[0,-1].astype(mx.float32); mx.eval(base_logits)
    assert finite({"logits":base_logits})
    saved = mx.load(str(CP / "adapters.safetensors"))
    assert len(saved) == 84 and sum(v.size for v in saved.values()) == 632832
    assert all(k.endswith((".lora_a", ".lora_b")) for k in saved)
    model, _ = load(str(MODEL), adapter_path=str(CP), lazy=False, trust_remote_code=False, tokenizer_config={"local_files_only":True})
    before_freeze = dict(tree_flatten(model.trainable_parameters()))
    trainable = freeze_lora_only(model, saved)
    assert all(bool(mx.all(trainable[k] == v).item()) for k,v in saved.items())
    params = dict(tree_flatten(model.parameters()))
    restored_base = {k.replace(".linear.", "."):v for k,v in params.items() if k not in saved}
    assert set(restored_base) == set(base_params)
    assert all(bool(mx.all(restored_base[k] == v).item()) for k,v in base_params.items())
    adam = mx.load(str(CP / "optimizer.safetensors"))
    optimizer = optim.Adam(learning_rate=5e-5, betas=[.9,.999], eps=1e-8, bias_correction=True)
    optimizer.init(model.trainable_parameters()); optimizer.state = tree_unflatten(list(adam.items())); mx.eval(optimizer.state)
    loaded_adam = dict(tree_flatten(optimizer.state))
    assert set(loaded_adam) == set(adam)
    assert all(bool(mx.all(loaded_adam[k] == v).item()) for k,v in adam.items())
    assert int(loaded_adam["step"].item()) == 2 and finite(optimizer.state)
    rng_file = mx.load(str(CP / "rng.safetensors"))
    mx.random.state = [rng_file[str(i)] for i in range(len(rng_file))]
    assert all(bool(mx.all(v == rng_file[str(i)]).item()) for i,v in enumerate(mx.random.state))
    logits = model(probe)[0,-1].astype(mx.float32); mx.eval(logits)
    assert finite({"logits":logits})
    delta = float(mx.max(mx.abs(logits-base_logits)).item()); assert delta > 0
    assert set(dict(tree_flatten(model.trainable_parameters()))) == set(saved)
    assert all(bool(mx.all(restored_base[k] == v).item()) for k,v in base_params.items())
    assert digest(MODEL / "model.safetensors") == before
    result = {
        "status":"verified_step2_load_only_not_smoke_continuation",
        "optimizer_updates_executed":0, "generated_predictions":0,
        "model_revision":MODEL.name, "model_sha256":before,
        "adapter_sha256":digest(CP / "adapters.safetensors"),
        "checkpoint_file_sha256":{p.name:digest(p) for p in sorted(CP.iterdir()) if p.is_file()},
        "source_sha256":{p.name:digest(p) for p in [Path(__file__),ROOT / "scripts/smoke_functiongemma_m22.py"]},
        "base_tensors":len(base_params), "base_dtype":"BF16", "base_parameters":268098176,
        "trainable_tensors_before_corrected_freeze":len(before_freeze),
        "trainable_tensors":len(trainable), "trainable_parameters":632832,
        "adapter_tensors_equal":True, "all_in_memory_base_tensors_equal_original":True,
        "base_weight_file_unchanged":True,
        "nonzero_lora_b_tensors":sum(bool(mx.any(v != 0).item()) for k,v in saved.items() if k.endswith(".lora_b")),
        "Adam_tensors_restored":len(adam), "Adam_step":2, "Adam_values_equal":True,
        "RNG_restored":True, "mask_checks":lengths, "probe_prompt_tokens":probe_ids,
        "probe_logit_max_abs_delta_vs_base":delta,
        "all_logits_and_optimizer_finite":True,
        "seconds":time.monotonic()-start, "peak_mlx_bytes":mx.get_peak_memory(),
        "limitation":"No corrected optimizer continuation executed; five authorized smoke updates already consumed. Pilot blocked."
    }
    save(OUT,result)
    print(json.dumps({k:v for k,v in result.items() if k != "probe_prompt_tokens"}),flush=True)

if __name__ == "__main__":
    main()
