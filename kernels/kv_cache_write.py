import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _kv_cache_write_kernel(KEY, VALUE, K_CACHE, V_CACHE, SLOTS, layer_idx, s_page, s_token, s_layer, PAGE_SIZE: tl.constexpr, ROW: tl.constexpr):
    # one program per new token: copy its (heads x head_size) keys and values into its cache slot
    token = tl.program_id(0)
    slot = tl.load(SLOTS + token).to(tl.int64)
    dst = (slot // PAGE_SIZE) * s_page + (slot % PAGE_SIZE) * s_token + layer_idx * s_layer + tl.arange(0, ROW)
    src = token.to(tl.int64) * ROW + tl.arange(0, ROW)
    tl.store(K_CACHE + dst, tl.load(KEY + src))
    tl.store(V_CACHE + dst, tl.load(VALUE + src))


@triton_op("engine::kv_cache_write", mutates_args={"k_cache", "v_cache"})
def kv_cache_write(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slots: torch.Tensor, layer_idx: int) -> None:
    # writes into the cache in place (k_flat[slots, layer] = key)
    _, page_size, _, heads, head_size = k_cache.shape
    key = key.reshape(-1, heads * head_size).contiguous()
    value = value.reshape(-1, heads * head_size).contiguous()
    s_page, s_token, s_layer = k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)
    wrap_triton(_kv_cache_write_kernel)[(key.shape[0],)](
        key, value, k_cache, v_cache, slots, layer_idx, s_page, s_token, s_layer,
        PAGE_SIZE=page_size, ROW=heads * head_size, num_warps=4)
