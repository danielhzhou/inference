from collections import defaultdict
from typing import List, Tuple
import torch
import torch.nn.functional as F

class PagedKVCache:
    def __init__(self, model_config, device, dtype):
        # llama2 params
        self.page_map = defaultdict(list) # request -> page numbers of pages allocated
        self.total_bytes = 4 * 1024**3 # 4 GiB
        self.n_layers = model_config.n_layers
        self.n_heads = model_config.n_heads
        self.head_size = model_config.head_size
        self.tokens_per_page = 16

        self.page_size = self.tokens_per_page * self.n_layers * self.n_heads * self.head_size * 2 * 2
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

        block_table = torch.tensor(rows, device=self.device)
        return block_table

    def write(self, request_ids: List[int], start_positions: List[int], layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if not request_ids or len(request_ids) != len(start_positions):
            raise ValueError("expected matching, nonempty request ids and start positions")
        B, T, n_head, head_size = key.shape

        if n_head != self.n_heads:
            raise ValueError("mismatch! num heads")
        if head_size != self.head_size:
            raise ValueError("mismatch! head dim")
        # write to the KV cache
        for request_id, start in zip(request_ids, start_positions):
            if request_id not in self.page_map:
                raise ValueError(f"request {request_id} does not exist")
            pages_needed = (start + T + self.tokens_per_page - 1) // self.tokens_per_page # ceil
            while len(self.page_map[request_id]) < pages_needed:
                self._palloc(request_id)

        block_table = self._create_block_table(request_ids)
        positions = torch.tensor(start_positions, device=self.device)[:, None] + torch.arange(T, device=self.device)[None, :]
        logical_page = positions // self.tokens_per_page                    
        physical_pages = torch.gather(block_table, 1, logical_page)
        offset = positions % self.tokens_per_page

        slots = (physical_pages * self.tokens_per_page + offset).flatten()
        self.k_flat[slots, layer_idx] = key.reshape(B * T, n_head, head_size)
        self.v_flat[slots, layer_idx] = value.reshape(B * T, n_head, head_size)
            

            # for t in range(T):
            #     token_pos = start_positions[b] + t

            #     logical_page = token_pos // self.tokens_per_page
            #     offset = token_pos % self.tokens_per_page

            #     while logical_page >= len(self.page_map[request_id]):
            #         self._palloc(request_id)

            #     physical_page = self.page_map[request_id][logical_page]

            #     self.k_cache[physical_page, offset, layer_idx] = key[b, t]
            #     self.v_cache[physical_page, offset, layer_idx] = value[b, t]

    def read(self, request_ids: List[int], seq_lens: List[int], layer_idx) -> Tuple[torch.Tensor, torch.Tensor]:
        # returns tuple of (keys, vals)
        if not request_ids or len(request_ids) != len(seq_lens):
            raise ValueError("expected matching, nonempty request_ids and seq_lens")
        max_len = max(seq_lens)
        padded_keys = []
        padded_vals = []
        for b, request_id in enumerate(request_ids):

            if request_id not in self.page_map:
                raise ValueError("request does not exist")

            if seq_lens[b] <= 0:
                raise ValueError(f"seq_len at batch idx {b} must be positive")

            tokens_left = seq_lens[b]
            k = []
            v = []

            for physical_page in self.page_map[request_id]:
                if tokens_left <= 0:
                    break

                tokens_to_read = min(self.tokens_per_page, tokens_left)

                k.append(self.k_cache[physical_page, :tokens_to_read, layer_idx])
                v.append(self.v_cache[physical_page, :tokens_to_read, layer_idx])

                tokens_left -= tokens_to_read

            if tokens_left > 0:
                raise ValueError("not enough KV tokens allocated")

            key = torch.cat(k, dim=0)
            val = torch.cat(v, dim=0)

            pad_len = max_len - key.shape[0]
            padded_key = F.pad(key, (0, 0, 0, 0, 0, pad_len))
            padded_keys.append(padded_key)
            padded_val = F.pad(val, (0, 0, 0, 0, 0, pad_len))
            padded_vals.append(padded_val)

        keys = torch.stack(padded_keys, dim=0)
        vals = torch.stack(padded_vals, dim=0)

        return (keys, vals)
            
    def get_page_table(self, request_id):
        # return page table for this request
        if request_id not in self.page_map:
            raise ValueError("request does not exist")

        return self.page_map[request_id]
