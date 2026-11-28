import json
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ModelConfig:
    n_embd: int
    n_heads: int
    n_layers: int
    eps: float
    multiple_of: int
    vocab_size: int
    block_size: int = 4096 

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_heads

    @classmethod
    def load_params(cls, path, vocab_size):
        params = json.loads(Path(path).read_text())

        return cls(
            n_embd=params["dim"],
            n_heads=params["n_heads"],
            n_layers=params["n_layers"],
            eps=params["norm_eps"],
            multiple_of=params["multiple_of"],
            vocab_size=vocab_size,
        )