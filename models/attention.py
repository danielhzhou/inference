import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import ModelConfig
from models.layers import apply_rope
from utils.platform import AttentionBackend, maybe_compile

class Attention(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER, compiled=False):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_heads = config.n_heads
        self.head_size = config.head_size
        self.wk = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wq = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wv = nn.Linear(self.n_embd, self.n_heads * self.head_size, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_size, self.n_embd, bias=False)

        self.attention_fn = self._select_attention(attention)
        self.rope = maybe_compile(apply_rope, compiled)

    def forward(self, x, freqs_cis, mask, meta, layer_id, kv_cache):
        B, T, C = x.shape

        q = self.wq(x) # (B, T, 4096)
        k = self.wk(x) 
        v = self.wv(x)

        # split into attention heads
        query = q.view(B, T, self.n_heads, self.head_size) # (B, T, 32, 128)
        key = k.view(B, T, self.n_heads, self.head_size)
        value = v.view(B, T, self.n_heads, self.head_size)

        query, key = self.rope(query, key, freqs_cis)

        kv_cache.write(meta, layer_id, key, value)

        out = self.attention_fn(query, kv_cache, meta, layer_id, mask)
   
        # mix the heads
        out = self.wo(out.reshape(B, T, C))

        return out
    
    def _eager_attention(self, query, kv_cache, meta, layer_id, mask):
        # general
        key, value = kv_cache.read(meta, layer_id)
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
        

    def _sdpa_attention(self, query, kv_cache, meta, layer_id, mask):
        key, value = kv_cache.read(meta, layer_id)
        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        if max(meta.start_positions) == 0:
            out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return out.transpose(1, 2) # (B, T, 32, 128)

    def _triton_attention(self, query, kv_cache, meta, layer_id, mask):
        # decode only. if T > 1, call SDPA
        if query.shape[1] > 1:
            return self._sdpa_attention(query, kv_cache, meta, layer_id, mask)
        from kernels.paged_attention import paged_attention_decode
        return paged_attention_decode(query, kv_cache, meta.block_table, meta.seq_lens, layer_id)

    def _select_attention(self, attention: AttentionBackend):
        # which implementation runs is decided by the caller
        if AttentionBackend(attention) is AttentionBackend.TRITON:
            return self._triton_attention
        return self._eager_attention
