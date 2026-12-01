from dataclasses import dataclass

@dataclass(frozen=True)
class EngineConfig:
    max_batch_size : int = 32
    max_seq_len : int = 2048
    prefill_chunk_size : int = 2048
    max_batched_tokens : int = 8192 # max per prefill step
    gpu_memory_utilization : float = 0.9 # fraction of GPU memory for weights, activations, kv cache
