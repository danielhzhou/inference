from enum import Enum
from functools import cache

import torch

class AttentionBackend(str, Enum):
    EAGER = "eager"    # PyTorch, any device
    TRITON = "triton"  # Triton paged-attention kernel for decode, CUDA

def choose_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.mps.is_available():
        return "mps"
    else:
        return "cpu"

def synchronize_helper(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

def choose_attention(device, attention: AttentionBackend | str | None = None) -> AttentionBackend:
    device = torch.device(device)
    if attention is None:
        return AttentionBackend.TRITON if device.type == "cuda" else AttentionBackend.EAGER
    attention = AttentionBackend(attention)
    if attention is AttentionBackend.TRITON and device.type != "cuda":
        raise ValueError(f"the Triton attention kernel needs CUDA, got {device.type}")
    return attention

def uses_compile(attention: AttentionBackend) -> bool:
    # compile if we are on CUDA (AttentionBackend == TRITON)
    return AttentionBackend(attention) is AttentionBackend.TRITON

@cache
def maybe_compile(fn, enabled):
    if enabled:
        return torch.compile(fn, dynamic=True, fullgraph=True)
    return fn
