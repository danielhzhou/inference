from functools import cache

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

# paged kv cache + flash decoding
@triton.jit
def _paged_flash_decode_kernel(Q, K_CACHE, V_CACHE, BLOCK_TABLE, SEQ_LENS, PART_ACC, PART_MAX, PART_SUM, layer_idx, num_splits, S_PAGE, S_TOKEN, S_LAYER, S_HEAD, S_DIM, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, PAGE_SIZE: tl.constexpr, TABLE_STRIDE, SCALE: tl.constexpr, MAX_SPLITS: tl.constexpr):
    # one program per (sequence, head, split)
    batch_idx = tl.program_id(0)
    head_idx= tl.program_id(1)
    split_idx = tl.program_id(2)

    dims = tl.arange(0, HEAD_DIM)
    page_offsets = tl.arange(0,PAGE_SIZE)
    query_offsets = (batch_idx * NUM_HEADS + head_idx) * HEAD_DIM + dims
    query = tl.load(Q + query_offsets).to(tl.float32)
    seq_len = tl.load(SEQ_LENS + batch_idx)

    running_max = tl.full((), -float("inf"), tl.float32)
    running_sum = tl.full((), 0.0, tl.float32)
    accumulator = tl.zeros((HEAD_DIM,), tl.float32)
    num_pages=tl.cdiv(seq_len, PAGE_SIZE)

    # this split's pages
    pages_per_split = tl.cdiv(num_pages, num_splits)
    first_page = split_idx * pages_per_split
    last_page = tl.minimum(first_page + pages_per_split, num_pages)

    for logical_page in range(first_page, last_page):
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

    # partial result
    part = (batch_idx * NUM_HEADS + head_idx) * MAX_SPLITS + split_idx
    tl.store(PART_ACC + part * HEAD_DIM + dims, accumulator)
    tl.store(PART_MAX + part, running_max)
    tl.store(PART_SUM + part, running_sum)


@triton.jit
def _merge_splits_kernel(PART_ACC, PART_MAX, PART_SUM, OUT, num_splits, HEAD_DIM: tl.constexpr, MAX_SPLITS: tl.constexpr):
    # one program per (sequence, head)
    row = tl.program_id(0)
    dims = tl.arange(0, HEAD_DIM)
    splits = tl.arange(0, MAX_SPLITS)
    used = splits < num_splits
    parts = row * MAX_SPLITS + splits

    maxes = tl.load(PART_MAX + parts, mask=used, other=-float("inf"))
    sums = tl.load(PART_SUM + parts, mask=used, other=0.0)
    accumulators = tl.load(PART_ACC + parts[:, None] * HEAD_DIM + dims[None, :], mask=used[:, None], other=0.0)

    global_max = tl.max(maxes, axis=0)
    scale = tl.exp(maxes - global_max) # empty handled by e^(-inf)
    output = tl.sum(accumulators * scale[:, None], axis=0) / tl.sum(sums * scale, axis=0)
    tl.store(OUT + row * HEAD_DIM + dims, output)


# split count heuristic
PROGRAMS_PER_SM = 8
MIN_PAGES_PER_SPLIT = 4
MAX_SPLITS = 16 # power of 2

@cache
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count

@torch.compiler.assume_constant_result
def _sm_count():
    return _num_sms(torch.cuda.current_device())

def num_splits(batch, heads, max_pages):
    by_occupancy = (PROGRAMS_PER_SM * _sm_count() + batch * heads - 1) // (batch * heads)
    by_length = (max_pages + MIN_PAGES_PER_SPLIT - 1) // MIN_PAGES_PER_SPLIT
    return torch.sym_max(1, torch.sym_min(MAX_SPLITS, torch.sym_min(by_occupancy, by_length)))


@triton_op("engine::paged_flash_decode", mutates_args=())
def paged_flash_decode(query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor, layer_idx: int) -> torch.Tensor:
    B, T, H, D = query.shape
    assert T == 1, "decode only: one new token per sequence"
    page_size = k_cache.shape[1]

    q = query[:, 0].contiguous()
    out = torch.empty_like(q)

    splits = num_splits(B, H, block_table.shape[1])
    part_acc = torch.empty((B, H, MAX_SPLITS, D), device=q.device, dtype=torch.float32)
    part_max = torch.empty((B, H, MAX_SPLITS), device=q.device, dtype=torch.float32)
    part_sum = torch.empty_like(part_max)

    wrap_triton(_paged_flash_decode_kernel)[(B, H, splits)](q, k_cache, v_cache, block_table, seq_lens, part_acc, part_max, part_sum, layer_idx, splits, *k_cache.stride(), NUM_HEADS=H, HEAD_DIM=D, PAGE_SIZE=page_size, TABLE_STRIDE=block_table.stride(0), SCALE=D**-0.5, MAX_SPLITS=MAX_SPLITS, num_warps=4)
    wrap_triton(_merge_splits_kernel)[(B * H,)](part_acc, part_max, part_sum, out, splits, HEAD_DIM=D, MAX_SPLITS=MAX_SPLITS, num_warps=4)
    return out.unsqueeze(1)
