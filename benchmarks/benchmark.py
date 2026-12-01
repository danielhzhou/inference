"""Llama 2 7B: InferenceEngine vs vLLM on one Modal GPU, both run end to end through their schedulers.

    modal run benchmarks/benchmark.py                   # both engines
    modal run benchmarks/benchmark.py --stages engine   # one engine
    modal run benchmarks/benchmark.py --stages convert  # once: Meta checkpoint -> HF for vLLM
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/bench"
WEIGHTS = f"{REMOTE_ROOT}/llama-2-7b"
HF_DIR = f"{WEIGHTS}/hf"
VOLUME_NAME = os.environ.get("LLAMA_BENCH_VOLUME", "llama2-full-model-benchmark")
GPU = os.environ.get("BENCH_GPU", "A10")

CONFIGS = [(1, 128), (1, 2048), (8, 128), (4, 2048), (32, 128)]  # (batch, prompt tokens)
NEW_TOKENS = 128
TRIALS = 3
MAX_BATCH = 32  # both engines
GPU_MEMORY_UTILIZATION = 0.85  # both engines

volume = modal.Volume.from_name(VOLUME_NAME)
app = modal.App("llama2-engine-vs-vllm")

convert_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.8.0", "safetensors==0.6.2", "numpy==2.2.6", "packaging", extra_index_url="https://download.pytorch.org/whl/cpu"
)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "g++")
    .uv_pip_install("vllm==0.11.0", "sentencepiece")
    .env({"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
    .add_local_dir(REPO_ROOT / "models", f"{REMOTE_ROOT}/models", ignore=["__pycache__", "old"])
    .add_local_dir(REPO_ROOT / "engine", f"{REMOTE_ROOT}/engine", ignore=["__pycache__"])
    .add_local_dir(REPO_ROOT / "kernels", f"{REMOTE_ROOT}/kernels", ignore=["__pycache__"])
    .add_local_dir(REPO_ROOT / "utils", f"{REMOTE_ROOT}/utils", ignore=["__pycache__"])
)


def make_prompt_ids(sp, batch, length):
    topics = ["computers", "astronomy", "gardening", "music", "mathematics", "history", "cooking", "ocean life"]
    ending = sp.encode("\nA useful lesson from this is", out_type=int)
    rows = []
    for index in range(batch):
        text = (f"This is a passage about {topics[index % len(topics)]}. Learning begins with careful observation. "
                "We can ask questions, compare explanations, and test our ideas. Simple examples often help us understand a difficult subject. ")
        body = sp.encode(text, out_type=int)
        body_len = length - 1 - len(ending)
        tokens = [sp.bos_id()] + (body * (body_len // len(body) + 1))[:body_len] + ending
        assert len(tokens) == length
        rows.append(tokens)
    return rows


def summarize(samples, batch, new_tokens):
    prefill_times = []
    decode_times = []
    for s in samples:
        prefill_times.append(s["prefill_s"])
        decode_times.append(s["decode_s"])
    prefill = statistics.median(prefill_times)
    decode = statistics.median(decode_times)
    return {
        "median_prefill_s": prefill,
        "median_decode_s": decode,
        "median_total_s": prefill + decode,
        "decode_ms_per_step": decode * 1000 / (new_tokens - 1),
        "decode_output_tok_per_s": batch * (new_tokens - 1) / decode,
        "total_output_tok_per_s": batch * new_tokens / (prefill + decode),
    }


@app.function(image=convert_image, cpu=4, memory=30720, timeout=1200, volumes={WEIGHTS: volume})
def convert():
    import torch
    from safetensors.torch import save_file

    out = Path(HF_DIR)
    if (out / "model.safetensors").exists():
        return "already converted"
    params = json.loads(Path(f"{WEIGHTS}/params.json").read_text())
    dim, n_heads, n_layers = params["dim"], params["n_heads"], params["n_layers"]
    src = torch.load(f"{WEIGHTS}/consolidated.00.pth", map_location="cpu", weights_only=True, mmap=True)

    # Meta -> HF rotary layout
    def permute(w):
        return w.view(n_heads, dim // n_heads // 2, 2, dim).transpose(1, 2).reshape(dim, dim)

    names = {"attention.wo": "self_attn.o_proj", "attention.wv": "self_attn.v_proj",
             "feed_forward.w1": "mlp.gate_proj", "feed_forward.w2": "mlp.down_proj", "feed_forward.w3": "mlp.up_proj",
             "attention_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
    dst = {"model.embed_tokens.weight": src["tok_embeddings.weight"], "model.norm.weight": src["norm.weight"],
           "lm_head.weight": src["output.weight"]}
    for i in range(n_layers):
        p, q = f"layers.{i}.", f"model.layers.{i}."
        dst[q + "self_attn.q_proj.weight"] = permute(src[p + "attention.wq.weight"])
        dst[q + "self_attn.k_proj.weight"] = permute(src[p + "attention.wk.weight"])
        for meta, hf in names.items():
            dst[q + hf + ".weight"] = src[p + meta + ".weight"]
    for k, v in dst.items():
        dst[k] = v.to(torch.float16).contiguous()
    assert len(dst) == 3 + 9 * n_layers

    vocab, hidden = dst["model.embed_tokens.weight"].shape
    config = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "torch_dtype": "float16",
        "hidden_size": hidden, "intermediate_size": dst["model.layers.0.mlp.gate_proj.weight"].shape[0],
        "num_attention_heads": n_heads, "num_key_value_heads": n_heads, "num_hidden_layers": n_layers,
        "rms_norm_eps": params["norm_eps"], "vocab_size": vocab, "max_position_embeddings": 4096,
        "rope_theta": 10000.0, "hidden_act": "silu", "tie_word_embeddings": False,
        "bos_token_id": 1, "eos_token_id": 2, "attention_bias": False, "mlp_bias": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    save_file(dst, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": 2}))
    volume.commit()
    return f"wrote {len(dst)} tensors, config {config}"


def bench_vllm(configs, new_tokens, trials):
    import time
    import sentencepiece as spm
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    sp = spm.SentencePieceProcessor(model_file=f"{WEIGHTS}/tokenizer.model")
    started = time.perf_counter()
    llm = LLM(model=HF_DIR, dtype="float16", max_model_len=4096, skip_tokenizer_init=True,
              enable_prefix_caching=False,  # prompts repeat across trials
              max_num_seqs=MAX_BATCH, gpu_memory_utilization=GPU_MEMORY_UTILIZATION, seed=0)
    startup_s = time.perf_counter() - started
    try:
        cache_config = llm.llm_engine.vllm_config.cache_config
        kv_tokens = cache_config.num_gpu_blocks * cache_config.block_size
    except (AttributeError, TypeError):
        kv_tokens = None
    print(f"vLLM {vllm.__version__} ready in {startup_s:.1f}s, KV cache {kv_tokens} tokens", flush=True)

    def run(prompts, n):
        params = SamplingParams(temperature=0.0, max_tokens=n, min_tokens=n, ignore_eos=True, detokenize=False)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        tokens = []
        for o in outs:
            tokens.append(list(o.outputs[0].token_ids))
        return time.perf_counter() - t0, tokens

    results = []
    for batch, length in configs:
        assert kv_tokens is None or kv_tokens >= batch * (length + new_tokens), (kv_tokens, batch, length)
        prompts = []
        for row in make_prompt_ids(sp, batch, length):
            prompts.append(TokensPrompt(prompt_token_ids=row))
        run(prompts, new_tokens)  # warmup
        samples = []
        for trial in range(trials):
            first_s, _ = run(prompts, 1)
            total_s, tokens = run(prompts, new_tokens)
            for t in tokens:
                assert len(t) == new_tokens
            samples.append({"trial": trial, "prefill_s": first_s, "decode_s": total_s - first_s, "total_s": total_s})
            print(f"vLLM B={batch} P={length} trial={trial}: first token {first_s:.4f}s, total {total_s:.4f}s", flush=True)
        results.append({"batch": batch, "prompt_tokens": length, "samples": samples,
                        "summary": summarize(samples, batch, new_tokens), "generated_token_ids": tokens,
                        "sample_text": sp.decode(tokens[0])})
    return {"engine": "vllm", "version": vllm.__version__,
            "gpu": torch.cuda.get_device_name(0), "kv_cache_tokens": kv_tokens, "startup_s": startup_s,
            "results": results}


def bench_engine(configs, new_tokens, trials):
    import sys
    import time

    import torch
    import triton

    os.chdir(REMOTE_ROOT)
    sys.path.insert(0, REMOTE_ROOT)
    from engine.config import EngineConfig
    from engine.inference_engine import InferenceEngine
    from engine.request import InferenceRequest

    started = time.perf_counter()
    engine = InferenceEngine(WEIGHTS, EngineConfig(max_batch_size=MAX_BATCH, gpu_memory_utilization=GPU_MEMORY_UTILIZATION), device="cuda")
    assert hasattr(engine.model.step, "_torchdynamo_orig_callable"), "expected the compiled step on CUDA"
    torch.cuda.synchronize()
    startup_s = time.perf_counter() - started
    cache = engine.kv_cache
    kv_tokens = (cache.num_pages - 1) * cache.tokens_per_page
    print(f"Engine ready in {startup_s:.1f}s, KV cache {kv_tokens} tokens", flush=True)
    sp = engine.tokenizer
    next_id = 0

    def run(prompts, n):
        nonlocal next_id
        requests = []
        for prompt in prompts:
            requests.append(InferenceRequest(prompt=prompt, max_tokens=len(prompt) + n, id=next_id,
                                             generated_tokens=[], temperature=0.0, ignore_eos=True))
            next_id += 1
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for request in requests:
            engine.add_request(request)
        while engine.has_unfinished_requests():
            engine.step()
        torch.cuda.synchronize()
        tokens = []
        for request in requests:
            tokens.append(request.generated_tokens)
        return time.perf_counter() - t0, tokens

    results = []
    for batch, length in configs:
        pages = batch * -(-(length + new_tokens) // cache.tokens_per_page)
        assert pages < cache.num_pages, (cache.num_pages, batch, length)
        prompts = make_prompt_ids(sp, batch, length)
        run(prompts, new_tokens)  # warmup
        samples = []
        for trial in range(trials):
            first_s, _ = run(prompts, 1)
            total_s, tokens = run(prompts, new_tokens)
            for t in tokens:
                assert len(t) == new_tokens
            samples.append({"trial": trial, "prefill_s": first_s, "decode_s": total_s - first_s, "total_s": total_s})
            print(f"engine B={batch} P={length} trial={trial}: first token {first_s:.4f}s, total {total_s:.4f}s", flush=True)
        results.append({"batch": batch, "prompt_tokens": length, "samples": samples,
                        "summary": summarize(samples, batch, new_tokens), "generated_token_ids": tokens,
                        "sample_text": sp.decode(tokens[0])})
    return {"engine": "this repo (InferenceEngine)", "torch": torch.__version__, "triton": triton.__version__,
            "gpu": torch.cuda.get_device_name(0), "kv_cache_tokens": kv_tokens, "startup_s": startup_s,
            "results": results}


STAGES = {"engine": lambda: bench_engine(CONFIGS, NEW_TOKENS, TRIALS),
          "vllm": lambda: bench_vllm(CONFIGS, NEW_TOKENS, TRIALS)}


def run_stage(stage, out_path):
    Path(out_path).write_text(json.dumps(STAGES[stage]()))


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=3600, volumes={WEIGHTS: volume})
def bench(stages):
    import subprocess
    import sys

    here = Path(__file__).resolve()
    reports = {}
    for stage in stages:
        out = f"/tmp/{stage}.json"
        code = f"import sys; sys.path.insert(0, {str(here.parent)!r}); import {here.stem} as b; b.run_stage({stage!r}, {out!r})"
        result = subprocess.run([sys.executable, "-c", code])
        if result.returncode == 0:
            reports[stage] = json.loads(Path(out).read_text())
        else:
            print(f"{stage} failed with exit code {result.returncode}", flush=True)
    return reports


@app.local_entrypoint()
def main(stages: str = "engine,vllm", out_dir: str = "benchmarks/results/raw"):
    if stages == "convert":
        print(convert.remote())
        return
    stage_names = []
    for s in stages.split(","):
        stage_names.append(s.strip())
    reports = bench.remote(stage_names)
    for name, report in reports.items():
        report["created_utc"] = datetime.now(timezone.utc).isoformat()
        report["settings"] = {"gpu_requested": GPU, "configs": CONFIGS, "new_tokens": NEW_TOKENS, "trials": TRIALS,
                              "dtype": "float16", "selection": "greedy", "eos_stopping": False,
                              "tokens_read_back": "every step", "max_batch": MAX_BATCH,
                              "gpu_memory_utilization": GPU_MEMORY_UTILIZATION}
        path = Path(out_dir) / f"engine_vs_vllm_{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n{report['engine']} on {report['gpu']}: saved {path}")
        for row in report["results"]:
            r = row["summary"]
            print(f"  B={row['batch']:>3} P={row['prompt_tokens']:>5}  prefill {r['median_prefill_s'] * 1000:7.1f} ms  "
                  f"decode {r['decode_ms_per_step']:5.2f} ms/step  total {r['median_total_s']:.3f} s")
    if "engine" in reports and "vllm" in reports:
        same = []
        for a, b in zip(reports["engine"]["results"], reports["vllm"]["results"]):
            same.append(a["generated_token_ids"] == b["generated_token_ids"])
        print(f"greedy tokens identical to vllm: {same}")
