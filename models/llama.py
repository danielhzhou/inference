import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import Attention
from models.config import ModelConfig
from models.layers import RMSNorm, FeedForward, precompute_complex_exponential_freqs
from utils.platform import AttentionBackend, maybe_compile, uses_compile

# transformer block
class AttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()

        self.attention = Attention(config=config, attention=attention)
        self.feed_forward = FeedForward(config.n_embd, config.multiple_of)
        self.attention_norm = RMSNorm(config.n_embd, config.eps)
        self.ffn_norm = RMSNorm(config.n_embd, config.eps)

    def forward(self, x, freqs_cis, mask, meta, layer_id, kv_cache):
        # residual connections
        x = x + self.attention(self.attention_norm(x), freqs_cis, mask, meta, layer_id, kv_cache)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x

class Transformer(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()
        self.config = config
        # stored as real (cos, sin) pairs: the compiler can't handle complex tensors
        freqs_cis = precompute_complex_exponential_freqs(config.head_size, config.block_size)
        self.register_buffer("freqs_cis", torch.view_as_real(freqs_cis), persistent=False)
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.n_embd)

        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(AttentionBlock(config=config, attention=attention))

        self.norm = RMSNorm(config.n_embd, config.eps)

        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # compile whole step
        self.step = maybe_compile(self.forward_step, uses_compile(attention))

    @torch.inference_mode()
    def forward(self, input, start_positions, request_ids, kv_cache, last_position_only=True):
        meta = kv_cache.prepare_step(request_ids, start_positions, input.shape[1])
        return self.step(input, meta, kv_cache, last_position_only)

    def forward_step(self, input, meta, kv_cache, last_position_only):
        positions = meta.positions
        freqs_cis = self.freqs_cis[positions] # (cos, sin) pairs, shared by every layer
        tok_emb = self.tok_embeddings(input)

        key_positions = torch.arange(meta.key_slots.shape[1], device=input.device)
        mask = key_positions[None, None, :] <= positions[:, :, None] # (B, T, max_context_length)
        mask = mask.unsqueeze(1)

        for layer_id, layer in enumerate(self.layers):
            tok_emb = layer(tok_emb, freqs_cis, mask, meta, layer_id, kv_cache)

        # for prefill, skip logits of intermediate tokens
        if last_position_only:
            tok_emb = tok_emb[:, -1:]
        tok_emb = self.norm(tok_emb)
        return self.output(tok_emb)
