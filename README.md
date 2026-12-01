# Llama 2 7B Inference Engine

Llama 2 7B built from scratch in PyTorch, with a serving scheduler, continuous batching, and a paged KV cache.

## Benchmark

See [benchmarks/benchmark.py](benchmarks/benchmark.py) for the benchmark.

**Test configuration:**
- Hardware: NVIDIA A10 (24 GB), on Modal
- Model: Llama 2 7B, fp16
- Requests: batches of 1-32 sequences, 128 or 2,048 prompt tokens each
- Output length: 128 tokens per sequence, greedy (identical outputs from both engines)
- Both engines run end to end through their scheduler: this repo's `InferenceEngine`, vLLM 0.11.0's `LLM.generate` with default settings; median of 3 runs

**Performance results:**

| Batch × prompt | Output tokens | Time (s): ours / vLLM | Throughput (tokens/s): ours / vLLM |
|---|---|---|---|
| 1 × 128 | 128 | 4.04 / 3.81 | 31.7 / 33.6 |
| 1 × 2048 | 128 | 4.75 / 4.51 | 26.9 / 28.4 |
| 8 × 128 | 1,024 | 4.44 / 4.45 | 230.7 / 230.0 |
| 4 × 2048 | 512 | 7.01 / 6.90 | 73.1 / 74.2 |
| 32 × 128 | 4,096 | 6.22 / 6.09 | 658.5 / 673.1 |

Within 2% of vLLM at batch 4–32 (0.3% faster at 8×128), and 5–6% slower at batch 1

## Code

**[models/](models/)**: the Llama 2 model.
- [config.py](models/config.py): `ModelConfig`, built from Meta's `params.json`.
- [layers.py](models/layers.py): RMSNorm, SwiGLU feed-forward, and RoPE.
- [attention.py](models/attention.py): attention, reading and writing the paged KV cache.
- [llama.py](models/llama.py): transformer blocks and the full `Transformer`.
- [loader.py](models/loader.py): `load_model`, which builds the model on the target device and dtype and loads a Meta checkpoint.
- [old/llama_no_kv_cache.py](models/old/llama_no_kv_cache.py): uncached baseline.

**[engine/](engine/)**: serving.
- [inference_engine.py](engine/inference_engine.py): `InferenceEngine`: request admission, chunked prefill batched across requests under a per-step token budget, batched decoding, greedy or temperature sampling, and a KV cache sized from free GPU memory.
- [paged_kv_cache.py](engine/paged_kv_cache.py): KV page allocation and storage.
- [request.py](engine/request.py): `InferenceRequest` (prompt, token limit, temperature, `ignore_eos`).
- [config.py](engine/config.py): `EngineConfig` (batch size, prefill chunk size and token budget, GPU memory share).

**[utils/platform.py](utils/platform.py)**: device and backend choices: device selection and synchronization, attention backend selection, and the torch.compile policy.

**[kernels/paged_attention.py](kernels/paged_attention.py)**: Flash-Decoding (split-KV) Triton decode attention over the paged KV cache.

**[kernels/kv_cache_write.py](kernels/kv_cache_write.py)**: in-place Triton KV-cache write, usable inside the compiled step.

**[scripts/generate.py](scripts/generate.py)**: generation from a prompt through `InferenceEngine`.

**[benchmarks/benchmark.py](benchmarks/benchmark.py)**: `InferenceEngine` vs vLLM on one Modal GPU: `modal run benchmarks/benchmark.py`.

Set up the environment with [uv](https://docs.astral.sh/uv/) (`uv sync`, or `uv sync --group bench` for the benchmark scripts), then run `uv run python -m scripts.generate` from the repo root. Requires the Llama 2 7B checkpoint (with its `tokenizer.model`) in `llama-2-7b/`.

```python
from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine
from engine.request import InferenceRequest

engine = InferenceEngine("./llama-2-7b", EngineConfig())
prompt = [engine.tokenizer.bos_id()] + engine.tokenizer.encode("The capital of France is")
request = InferenceRequest(prompt=prompt, max_tokens=len(prompt) + 32, id=0, generated_tokens=[], temperature=0.0)
engine.add_request(request)
while engine.has_unfinished_requests():
    engine.step()
print(engine.tokenizer.decode(request.generated_tokens))
```

## Progress

- [x] Llama 2 7B: RMSNorm, MHA, SwiGLU, and RoPE
- [x] Chunked prefill and batched decoding across different context lengths
- [x] Per-request KV page allocation and reuse
- [x] Continuous batching and request scheduling
- [x] Triton paged attention kernel for decoding
- [x] Flash-Decoding (split-KV) for long-context decode
- [x] Whole-step torch.compile and SDPA prefill
- [x] Batched prefill across requests, under a per-step token budget
- [ ] CUDA graphs for decoding
- [ ] Mixed prefill/decode batching
- [ ] Quantization
- [ ] Speculative decoding
