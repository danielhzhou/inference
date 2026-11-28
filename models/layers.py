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

# allow pytorch broadcasts
def reshape_for_broadcast(freqs_cis):
    return freqs_cis.unsqueeze(2)

def apply_rope(query, key, freqs_cis):
    q = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
    k = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
    # allow pytorch to broadcast the tensor
    freqs_cis = reshape_for_broadcast(freqs_cis) 
    # perform rotation
    q_out = torch.view_as_real(q * freqs_cis).flatten(3)
    k_out = torch.view_as_real(k * freqs_cis).flatten(3)
    return q_out.type_as(query), k_out.type_as(key)    