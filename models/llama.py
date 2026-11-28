import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import Attention, AttentionBackend
from models.config import ModelConfig
from models.layers import RMSNorm, FeedForward, precompute_complex_exponential_freqs

# transformer block
class AttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()

        self.attention = Attention(config=config, attention=attention)
        self.feed_forward = FeedForward(config.n_embd, config.multiple_of)
        self.attention_norm = RMSNorm(config.n_embd, config.eps)
        self.ffn_norm = RMSNorm(config.n_embd, config.eps)

    def forward(self, x, freqs_cis, start_positions, mask, request_ids, layer_id, kv_cache):
        # residual connections
        x = x + self.attention(self.attention_norm(x), freqs_cis, start_positions, mask, request_ids, layer_id, kv_cache)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x

class Transformer(nn.Module):
    def __init__(self, config: ModelConfig, attention: AttentionBackend = AttentionBackend.EAGER):
        super().__init__()
        self.config = config

        freqs_cis = precompute_complex_exponential_freqs(config.head_size, config.block_size)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.n_embd)

        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(AttentionBlock(config=config, attention=attention))

        self.norm = RMSNorm(config.n_embd, config.eps)

        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    
    @torch.inference_mode()
    def forward(self, input, start_positions, request_ids, kv_cache):
        B, T = input.shape

        starts = torch.as_tensor(start_positions, dtype=torch.long, device=input.device)
        offsets = torch.arange(T, device=input.device)

        positions = starts[:, None] + offsets[None, :]
        freqs_cis = self.freqs_cis[positions]
        tok_emb = self.tok_embeddings(input)

        max_context_length = max(start_positions) + T
        key_positions = torch.arange(max_context_length, device = input.device)

        mask = key_positions[None, None, :] <= positions[:, :, None] # (B, T, max_context_length)
        mask = mask.unsqueeze(1)

        for layer_id, layer in enumerate(self.layers):
            tok_emb = layer(tok_emb, freqs_cis, start_positions, mask, request_ids, layer_id, kv_cache)

        tok_emb = self.norm(tok_emb)
        final = self.output(tok_emb)
        return final
