from dataclasses import dataclass

@dataclass(frozen=True)
class EngineConfig:
    max_batch_size : int = 4
    max_seq_len : int = 2048
    prefill_chunk_size : int = 2048