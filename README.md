# Llama 2 7B Inference Engine

Llama 2 7B built from scratch in PyTorch, with a serving scheduler, continuous batching, and a paged KV cache.

## Code

**[models/](models/)**: the Llama 2 model.
- [config.py](models/config.py): `ModelConfig`, built from Meta's `params.json`.
- [layers.py](models/layers.py): RMSNorm, SwiGLU feed-forward, and RoPE.
- [attention.py](models/attention.py): attention, reading and writing the paged KV cache.
- [llama.py](models/llama.py): transformer blocks and the full `Transformer`.
- [loader.py](models/loader.py): `load_model`, which builds the model on the target device and dtype and loads a Meta checkpoint.
- [old/llama_no_kv_cache.py](models/old/llama_no_kv_cache.py): uncached baseline.

**[engine/](engine/)**: serving.
- [inference_engine.py](engine/inference_engine.py): scheduling, prefill, and batched decoding.
- [paged_kv_cache.py](engine/paged_kv_cache.py): KV page allocation and storage.
- [request.py](engine/request.py): `InferenceRequest`.
- [config.py](engine/config.py): `EngineConfig` (batch size, sequence length, prefill chunk size).

**[utils/platform.py](utils/platform.py)**: device and backend choices: device selection and synchronization, attention backend selection, and the torch.compile policy.

**[kernels/paged_attention.py](kernels/paged_attention.py)**: Triton decode attention with direct KV-page access and online softmax.

**[scripts/generate.py](scripts/generate.py)**: standalone generation from a prompt.

**[benchmarks/](benchmarks/)**: comparisons against vLLM and profiling, on one local GPU ([bench_local.py](benchmarks/bench_local.py), [run_a5000.sh](benchmarks/run_a5000.sh)) or on Modal (`*_modal.py`), with write-ups in [benchmarks/results/](benchmarks/results/).

Set up the environment with [uv](https://docs.astral.sh/uv/) (`uv sync`, or `uv sync --group bench` for the benchmark scripts), then run `uv run python -m scripts.generate` from the repo root. Requires the Llama 2 7B checkpoint in `llama-2-7b/` and access to the `meta-llama/Llama-2-7b-hf` tokenizer.

## Results

On **1×H100**:

- Pre-allocated KV caching improved throughput **7.74× at 2K context** versus no cache ([original manual benchmark](benchmarks/results/kv_cache_vs_no_cache_results.md)).
- Triton paged attention achieved **8.25× faster full-model decode** (4.011 s → 0.486 s) versus the PyTorch attention baseline, and **1.13× faster total generation** including prefill.

## Progress

- [x] Llama 2 7B: RMSNorm, MHA, SwiGLU, and RoPE
- [x] Chunked prefill and batched decoding across different context lengths
- [x] Per-request KV page allocation and reuse
- [x] Continuous batching and request scheduling
- [x] Triton paged attention kernel for decoding
- [ ] Mixed prefill/decode batching
- [ ] Quantization
- [ ] Speculative decoding
