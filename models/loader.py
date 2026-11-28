from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import torch

from models.attention import AttentionBackend
from models.config import ModelConfig
from models.llama import Transformer

META_WEIGHTS_FILE = "consolidated.00.pth"
META_PARAMS_FILE = "params.json"

@contextmanager
def default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)

def choose_attention(device, attention: AttentionBackend | str | None = None) -> AttentionBackend:
    device = torch.device(device)
    if attention is None:
        return AttentionBackend.TRITON if device.type == "cuda" else AttentionBackend.EAGER
    attention = AttentionBackend(attention)
    if attention is AttentionBackend.TRITON and device.type != "cuda":
        raise ValueError(f"the Triton attention kernel needs CUDA, got {device.type}")
    return attention

def load_model(ckpt_dir, device, dtype, checkpoint_ignore_keys: Iterable[str] = (), attention: AttentionBackend | str | None = None) -> tuple[Transformer, ModelConfig]:
    path = Path(ckpt_dir)
    weights = torch.load(
        path / META_WEIGHTS_FILE,
        weights_only=True,
        mmap=True
    )

    model_config = ModelConfig.load_params(path / META_PARAMS_FILE, vocab_size=weights["tok_embeddings.weight"].shape[0])
    for key in checkpoint_ignore_keys:
        weights.pop(key, None)

    with torch.device(device), default_dtype(dtype):
        model = Transformer(model_config, attention=choose_attention(device, attention))
    model.load_state_dict(weights, strict=True)

    return model, model_config
