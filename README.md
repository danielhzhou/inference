# Inference Engine

Inference engine matching vLLM inference speed for Llama2-7B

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

Within 2% of vLLM at batch 4–32 (0.3% faster at 8×128), and 5–6% slower at batch 1.

## Quick Start

```bash
uv sync
uv run python -m scripts.generate
```

Needs the Llama 2 7B Meta checkpoint (with its `tokenizer.model`) in `llama-2-7b/`.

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

To run the benchmark: `uv sync --group bench`, then `modal run benchmarks/benchmark.py`.

## Code

- **[models/](models/)**: Llama 2 7B
  - [llama.py](models/llama.py): transformer blocks and `Transformer`; the whole step is compiled with `torch.compile` on CUDA
  - [attention.py](models/attention.py): attention over the paged KV cache (SDPA for prefill, Triton for decode)
  - [layers.py](models/layers.py): RMSNorm, SwiGLU, RoPE
  - [config.py](models/config.py): `ModelConfig`, from Meta's `params.json`
  - [loader.py](models/loader.py): `load_model`: builds the model on the device and loads a Meta checkpoint
  - [old/](models/old/): uncached baseline
- **[engine/](engine/)**: serving
  - [inference_engine.py](engine/inference_engine.py): `InferenceEngine`: scheduling, batched prefill and decode, sampling
  - [paged_kv_cache.py](engine/paged_kv_cache.py): page allocation and per-step attention metadata
  - [request.py](engine/request.py): `InferenceRequest`
  - [config.py](engine/config.py): `EngineConfig`
- **[kernels/](kernels/)**: Triton kernels
  - [paged_attention.py](kernels/paged_attention.py): flash-decoding (split-KV) attention over the paged KV cache
  - [kv_cache_write.py](kernels/kv_cache_write.py): in-place KV cache write
- **[utils/platform.py](utils/platform.py)**: device, attention backend and compile selection
- **[scripts/generate.py](scripts/generate.py)**: generate from a prompt
- **[benchmarks/benchmark.py](benchmarks/benchmark.py)**: `InferenceEngine` vs vLLM on Modal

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
