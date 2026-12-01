from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple
import torch

@dataclass
class StepMetadata:
    request_ids: List[int]
    start_positions: List[int]
    positions: torch.Tensor
    slots: torch.Tensor
    key_slots: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    has_cached: bool

class PagedKVCache:
    def __init__(self, model_config, device, dtype, total_bytes=4 * 1024**3):
        # llama2 params
        self.page_map = defaultdict(list) # request -> page numbers of pages allocated
        self.total_bytes = total_bytes
        self.n_layers = model_config.n_layers
        self.n_heads = model_config.n_heads
        self.head_size = model_config.head_size
        self.tokens_per_page = 16

        self.page_size = self.tokens_per_page * self.n_layers * self.n_heads * self.head_size * 2 * dtype.itemsize
        self.num_pages = self.total_bytes // self.page_size
        self.device = device

        # continuous batching
        self.sequence_lengths = defaultdict(int)

        self.free = set([i for i in range(1, self.num_pages)])

        # actual memory block
        self.k_cache = torch.empty(self.num_pages, self.tokens_per_page, self.n_layers, self.n_heads, self.head_size, dtype=dtype, device=device)
        self.v_cache = torch.empty(self.num_pages, self.tokens_per_page, self.n_layers, self.n_heads, self.head_size, dtype=dtype, device=device)
        self.k_cache[0].zero_()
        self.v_cache[0].zero_()

        self.k_flat = self.k_cache.view(self.num_pages * self.tokens_per_page, self.n_layers, self.n_heads, self.head_size)
        self.v_flat = self.v_cache.view(self.num_pages * self.tokens_per_page, self.n_layers, self.n_heads, self.head_size)

    def add_request(self, request_id):
        # init request
        if request_id in self.page_map:
            raise ValueError("request exists already")

        self.page_map[request_id] = []

    def _palloc(self, request_id):
        # internally allocate a page
        if not self.free:
            raise RuntimeError("oom")

        allocated_page = self.free.pop()

        self.page_map[request_id].append(allocated_page)

        return allocated_page

    def free_request(self, request_id):
        # releases all pages owned by this request
        pages = self.page_map.pop(request_id, [])

        for page in pages:
            self.free.add(page)

    def _create_block_table(self, request_ids: List[int]) -> torch.Tensor:
        # output: (B, width)
        pad_length = 0
        for request_id in request_ids:
            pad_length = max(pad_length, len(self.page_map[request_id]))

        rows = []
        for request_id in request_ids:
            pages = self.page_map[request_id]
            padded = pages + [0] * (pad_length - len(self.page_map[request_id]))
            rows.append(padded)

        block_table = torch.tensor(rows, dtype=torch.int32, device=self.device)
        return block_table

    def prepare_step(self, request_ids: List[int], start_positions: List[int], num_tokens: int) -> StepMetadata:
        if not request_ids or len(request_ids) != len(start_positions):
            raise ValueError("expected matching, nonempty request ids and start positions")

        for request_id, start in zip(request_ids, start_positions):
            if request_id not in self.page_map:
                raise ValueError(f"request {request_id} does not exist")
            pages_needed = (start + num_tokens + self.tokens_per_page - 1) // self.tokens_per_page
            while len(self.page_map[request_id]) < pages_needed:
                self._palloc(request_id)

        block_table = self._create_block_table(request_ids)
        starts = torch.tensor(start_positions, dtype=torch.long, device=self.device)
        positions = starts[:, None] + torch.arange(num_tokens, device=self.device)[None, :]
        physical_pages = torch.gather(block_table, 1, positions // self.tokens_per_page)
        slots = (physical_pages * self.tokens_per_page + positions % self.tokens_per_page).flatten()

        seq_lens = starts + num_tokens
        max_seq_len = max(start_positions) + num_tokens
        key_positions = torch.arange(max_seq_len, device=self.device).expand(len(request_ids), -1)
        key_pages = torch.gather(block_table, 1, key_positions // self.tokens_per_page)
        key_slots = key_pages * self.tokens_per_page + key_positions % self.tokens_per_page
        key_slots = torch.where(key_positions < seq_lens[:, None], key_slots, 0)

        return StepMetadata(
            request_ids=request_ids,
            start_positions=start_positions,
            positions=positions,
            slots=slots,
            key_slots=key_slots,
            block_table=block_table,
            seq_lens=seq_lens.int(),
            has_cached=max(start_positions) > 0,
        )

    def write(self, meta: StepMetadata, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        B, T, n_head, head_size = key.shape
        if n_head != self.n_heads:
            raise ValueError("mismatch! num heads")
        if head_size != self.head_size:
            raise ValueError("mismatch! head dim")

        if self.k_cache.is_cuda:
            # kernel for in place write for compilation
            from kernels.kv_cache_write import kv_cache_write
            kv_cache_write(key, value, self.k_cache, self.v_cache, meta.slots, layer_idx)
            return
        self.k_flat[meta.slots, layer_idx] = key.reshape(B * T, n_head, head_size)
        self.v_flat[meta.slots, layer_idx] = value.reshape(B * T, n_head, head_size)

    def read(self, meta: StepMetadata, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # recreate for compilation (stop in place write due to two variables sharing the same memory)
        k_flat = self.k_cache.view(self.num_pages * self.tokens_per_page, self.n_layers, self.n_heads, self.head_size)
        v_flat = self.v_cache.view(self.num_pages * self.tokens_per_page, self.n_layers, self.n_heads, self.head_size)
        return k_flat[meta.key_slots, layer_idx], v_flat[meta.key_slots, layer_idx]

    def get_page_table(self, request_id):
        # return page table for this request
        if request_id not in self.page_map:
            raise ValueError("request does not exist")

        return self.page_map[request_id]
