import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

@triton.jit
def _paged_attention_decode_kernel(Q, K_CACHE, V_CACHE, BLOCK_TABLE, SEQ_LENS, OUT, layer_idx, S_PAGE, S_TOKEN, S_LAYER, S_HEAD, S_DIM, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, PAGE_SIZE: tl.constexpr, TABLE_STRIDE, SCALE: tl.constexpr):
    batch_idx = tl.program_id(0)
    head_idx= tl.program_id(1)

    dims = tl.arange(0, HEAD_DIM)
    page_offsets = tl.arange(0,PAGE_SIZE)
    query_offsets = (batch_idx * NUM_HEADS + head_idx) * HEAD_DIM + dims
    query = tl.load(Q + query_offsets).to(tl.float32)
    seq_len = tl.load(SEQ_LENS + batch_idx)

    running_max = tl.full((), -float("inf"), tl.float32)
    running_sum = tl.full((), 0.0, tl.float32)
    accumulator = tl.zeros((HEAD_DIM,), tl.float32)
    num_pages=tl.cdiv(seq_len, PAGE_SIZE)

    for logical_page in range(num_pages):
        physical_page = tl.load(BLOCK_TABLE + batch_idx * TABLE_STRIDE + logical_page).to(tl.int64)
        token_positions = logical_page * PAGE_SIZE + page_offsets
        valid_tokens = token_positions < seq_len

        cache_offsets = (physical_page * S_PAGE + page_offsets[:, None] * S_TOKEN
                         + layer_idx * S_LAYER + head_idx * S_HEAD + dims[None, :] * S_DIM)
        keys = tl.load(K_CACHE + cache_offsets, mask=valid_tokens[:, None], other=0.0).to(tl.float32)
        values = tl.load(V_CACHE + cache_offsets, mask = valid_tokens[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(keys * query[None, :], axis=1) * SCALE
        scores = tl.where(valid_tokens, scores, -float("inf"))
        page_max = tl.max(scores, axis = 0)
        new_max = tl.maximum(running_max, page_max)
        correction = tl.exp(running_max - new_max)
        weights=tl.exp(scores - new_max)

        accumulator = accumulator * correction + tl.sum(weights[:, None] * values, axis=0)
        running_sum = running_sum * correction + tl.sum(weights, axis=0)
        running_max = new_max

    output = accumulator / running_sum
    tl.store(OUT + query_offsets, output)


@triton_op("engine::paged_attention_decode", mutates_args=())
def paged_attention_decode(query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor, layer_idx: int) -> torch.Tensor:
    B, T, H, D = query.shape
    assert T == 1, "decode only: one new token per sequence"
    page_size = k_cache.shape[1]

    q = query[:, 0].contiguous()
    out = torch.empty_like(q)

    wrap_triton(_paged_attention_decode_kernel)[(B, H)](q, k_cache, v_cache, block_table, seq_lens, out, layer_idx, *k_cache.stride(), NUM_HEADS=H, HEAD_DIM=D, PAGE_SIZE=page_size, TABLE_STRIDE=block_table.stride(0), SCALE=D**-0.5, num_warps=4)
    return out.unsqueeze(1)
