import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import Attention
from models.config import ModelConfig
from models.layers import RMSNorm, FeedForward, precompute_complex_exponential_freqs
from utils.platform import AttentionBackend, uses_compile

# transformer block
class AttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER, compiled=False):
        super().__init__()

        self.attention = Attention(config=config, attention=attention, compiled=compiled)
        self.feed_forward = FeedForward(config.n_embd, config.multiple_of, compiled=compiled)
        self.attention_norm = RMSNorm(config.n_embd, config.eps, compiled=compiled)
        self.ffn_norm = RMSNorm(config.n_embd, config.eps, compiled=compiled)

    def forward(self, x, residual, freqs_cis, mask, meta, layer_id, kv_cache):
        if residual is None:
            residual = x
            h = self.attention_norm(x)
        else:
            h, residual = self.attention_norm(x, residual)
        h = self.attention(h, freqs_cis, mask, meta, layer_id, kv_cache)
        h, residual = self.ffn_norm(h, residual)
        return self.feed_forward(h), residual

class Transformer(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()
        self.config = config
        self.compiled = uses_compile(attention)

        freqs_cis = precompute_complex_exponential_freqs(config.head_size, config.block_size)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.n_embd)

        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(AttentionBlock(config=config, attention=attention, compiled=self.compiled))

        self.norm = RMSNorm(config.n_embd, config.eps, compiled=self.compiled)

        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    
    @torch.inference_mode()
    def forward(self, input, start_positions, request_ids, kv_cache, last_position_only=True):
        B, T = input.shape

        # prepare kv cache read / write metadata
        meta = kv_cache.prepare_step(request_ids, start_positions, T)
        positions = meta.positions
        freqs_cis = torch.view_as_real(self.freqs_cis[positions]) # (cos, sin) pairs, shared by every layer
        tok_emb = self.tok_embeddings(input)

        max_context_length = max(start_positions) + T
        key_positions = torch.arange(max_context_length, device = input.device)

        mask = key_positions[None, None, :] <= positions[:, :, None] # (B, T, max_context_length)
        mask = mask.unsqueeze(1)

        residual = None
        for layer_id, layer in enumerate(self.layers):
            tok_emb, residual = layer(tok_emb, residual, freqs_cis, mask, meta, layer_id, kv_cache)

        # for prefill, skip logits of intermediate tokens
        if last_position_only:
            tok_emb, residual = tok_emb[:, -1:], residual[:, -1:]
        tok_emb, _ = self.norm(tok_emb, residual)
        final = self.output(tok_emb)
        return final