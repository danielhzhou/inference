from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import ModelConfig
from models.layers import apply_rope

class AttentionBackend(str, Enum):
    EAGER = "eager"    # PyTorch, any device
    TRITON = "triton"  # Triton paged-attention kernel for decode, CUDA

class Attention(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_heads = config.n_heads
        self.head_size = config.head_size
        self.wk = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wq = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wv = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_size, self.n_embd, bias=False)

        self.attention_fn = self._select_attention(attention)

    def forward(self, x, freqs_cis, start_positions, mask, request_ids, layer_id, kv_cache):
        B, T, C = x.shape

        q = self.wq(x) # (B, T, 4096)
        k = self.wk(x) 
        v = self.wv(x)

        # split into attention heads
        query = q.view(B, T, self.n_heads, self.head_size) # (B, T, 32, 128)
        key = k.view(B, T, self.n_heads, self.head_size)
        value = v.view(B, T, self.n_heads, self.head_size)

        query, key = apply_rope(query, key, freqs_cis=freqs_cis)

        kv_cache.write(request_ids, start_positions, layer_id, key, value)

        out = self.attention_fn(query, kv_cache, request_ids, start_positions, layer_id, mask)
   
        # mix the heads
        out = self.wo(out.reshape(B, T, C))

        return out
    
    def _eager_attention(self, query, kv_cache, request_ids, start_positions, layer_id, mask):
        # general
        T = query.shape[1]
        end_positions = [start_positions[i] + T for i in range(len(start_positions))]
        key, value = kv_cache.read(request_ids, end_positions, layer_id)
        query = query.transpose(1, 2) # (B, 32, T, 128)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        wei = query @ key.transpose(-2, -1) * self.head_size**-0.5 # (B, 32, T, 128) @ (B, 32, 128, T) = (B, 32, T, start_pos + T)

        if mask is not None:
            wei = wei.masked_fill(~mask, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        out = wei @ value # (B, 32, T, 128)
        out = out.transpose(1, 2) # (B, T, 32, 128)
        return out
        

    def _triton_attention(self, query, kv_cache, request_ids, start_positions, layer_id, mask):
        # decode only. if T > 1, call normal attention
        if query.shape[1] > 1:
            return self._eager_attention(query, kv_cache, request_ids, start_positions, layer_id, mask)
        from kernels.paged_attention import paged_attention_decode
        return paged_attention_decode(query, kv_cache, request_ids, start_positions, layer_id)

    def _select_attention(self, attention: AttentionBackend):
        # which implementation runs is decided by the caller
        if AttentionBackend(attention) is AttentionBackend.TRITON:
            return self._triton_attention
        return self._eager_attention
