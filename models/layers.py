import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, n_embd, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.eps = eps

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self.norm(x.float()).type_as(x)
        return output * self.weight

class FeedForward(nn.Module):
    def __init__(self, n_embd, multiple_of):
        super().__init__()
        hidden_dim = int(n_embd * 8 / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, n_embd, bias=False)
        self.w3 = nn.Linear(n_embd, hidden_dim, bias=False)

    def forward(self, x):
        gate = F.silu(self.w1(x))
        values = self.w3(x)

        return self.w2(gate * values)

# RoPE
def precompute_complex_exponential_freqs(head_size, end, theta = 10000.0):
    """
    end = end index
    theta = scaling factor for frequency computation
    split tensor into groups of 2 to perform rotations
    return in complex64 datatype
    a + ib = r(cos(theta) + isin(theta))
    
    """
    # calc rotation freq, make sure head_size is even
    assert head_size % 2 == 0
    freqs = 1.0 / (theta ** (torch.arange(0, head_size, 2).float() / head_size)) 
    # array of positions
    t_pos = torch.arange(end, device=freqs.device) 
    # pos x freq
    freqs = torch.outer(t_pos, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs) # complex num for rotation
    return freqs_cis

def apply_rope(query, key, freqs_cis):
    cos = freqs_cis[..., 0].unsqueeze(2) # (B, T, 1, head_size / 2), broadcast over heads
    sin = freqs_cis[..., 1].unsqueeze(2)

    def rotate(x):
        pairs = x.float().unflatten(-1, (-1, 2)) # adjacent pairs
        x0, x1 = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
        return rotated.flatten(3).type_as(x)

    return rotate(query), rotate(key)