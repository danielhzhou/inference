from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List

import sentencepiece as spm
import torch
import torch.nn.functional as F

from engine.paged_kv_cache import PagedKVCache
from engine.request import InferenceRequest
from engine.config import EngineConfig

from models.loader import load_model
from utils.platform import choose_device

class FinishReason(Enum):
    EOS = 1
    LENGTH = 2
    ERROR = 3

@dataclass
class FinishedRequest:
    finish_reason: FinishReason
    output: str
    request: InferenceRequest

class InferenceEngine:
    def __init__(self, ckpt_dir, engine_config: EngineConfig, device=None, dtype=torch.float16):
        if device is None:
            self.device = choose_device()
        else:
            self.device = device
        self.engine_config = engine_config
        if engine_config.prefill_chunk_size > engine_config.max_batched_tokens:
            raise ValueError("prefill_chunk_size must fit in max_batched_tokens")

        self.model, model_config = load_model(ckpt_dir, self.device, dtype, checkpoint_ignore_keys={"rope.freqs"})
        self.model.eval()

        self.kv_cache = PagedKVCache(model_config, self.device, dtype, self._kv_cache_bytes())
        self.waiting_queue = deque() # list of requests
        self.ids_to_process = set() # dedupe by id
        self.processing_queue = [None] * self.engine_config.max_batch_size
        self.curr_running_requests = 0

        self.tokenizer = spm.SentencePieceProcessor(model_file=str(Path(ckpt_dir) / "tokenizer.model"))
        self.prefill_chunk_size = engine_config.prefill_chunk_size

    def _kv_cache_bytes(self) -> int:
        if torch.device(self.device).type != "cuda":
            # fixed 4GiB for non cuda
            return 4 * 1024**3
        free, total = torch.cuda.mem_get_info(self.device)
        kv_bytes = int(free - (1 - self.engine_config.gpu_memory_utilization) * total)
        if kv_bytes <= 0:
            raise RuntimeError("no gpu memory left for the kv cache")
        return kv_bytes

    def add_request(self, request: InferenceRequest) -> None:
        if request.id in self.ids_to_process:
            raise ValueError("id already exists")
        self.waiting_queue.append(request)
        self.ids_to_process.add(request.id)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting_queue) or self.curr_running_requests > 0

    def finish_request(self, request: InferenceRequest, finish_reason: FinishReason) -> FinishedRequest:
        all_tokens = request.prompt + request.generated_tokens
        output = self.tokenizer.decode(all_tokens)

        self.ids_to_process.remove(request.id)
        self.kv_cache.free_request(request.id)

        return FinishedRequest(finish_reason, output, request)

    def _sample(self, logits: torch.Tensor, requests: List[InferenceRequest]) -> List[int]:
        temperatures = []
        any_sampled = False
        for request in requests:
            temperatures.append(request.temperature)
            if request.temperature > 0:
                any_sampled = True

        next_tokens = logits.argmax(dim=-1)
        if any_sampled:
            t = torch.tensor(temperatures, dtype=torch.float32, device=logits.device)
            probs = F.softmax(logits.float() / t.clamp(min=1e-5)[:, None], dim=-1)
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
            next_tokens = torch.where(t > 0, sampled, next_tokens)
        return next_tokens.tolist()

    def prefill(self, requests: List[InferenceRequest]) -> None:
        # sample the first output token of each request whose prefill finishes
        groups = defaultdict(list) # chunk length -> requests
        budget = self.engine_config.max_batched_tokens
        for request in requests:
            chunk_size = min(self.prefill_chunk_size, len(request.prompt) - request.num_cached)
            if chunk_size > budget:
                break
            budget -= chunk_size
            groups[chunk_size].append(request)

        for chunk_size, group in groups.items():
            chunks = []
            start_positions = []
            request_ids = []
            for request in group:
                chunks.append(request.prompt[request.num_cached:request.num_cached + chunk_size])
                start_positions.append(request.num_cached)
                request_ids.append(request.id)

            tokens = torch.tensor(chunks, dtype=torch.long, device=self.device)

            logits = self.model(tokens, start_positions, request_ids, self.kv_cache)

            # prefill finished, sample first output
            done_rows = []
            done_requests = []
            for row, request in enumerate(group):
                request.num_cached += chunk_size
                if request.num_cached >= len(request.prompt):
                    done_rows.append(row)
                    done_requests.append(request)

            if done_requests:
                next_tokens = self._sample(logits[done_rows, -1, :], done_requests)
                for request, token_id in zip(done_requests, next_tokens):
                    request.generated_tokens.append(token_id)

    def decode(self, requests: List[InferenceRequest]) -> None:
        """Process one pending token per request in a batch,
        then sample one new token per request."""
        if not requests:
            return

        tokens = []
        start_positions = []
        request_ids = []
        # indices in requests correspond to indices within the B dimension
        for request in requests:
            tokens.append([request.generated_tokens[-1]])
            start_positions.append(request.num_cached)
            request_ids.append(request.id)

        tokens = torch.tensor(tokens, dtype=torch.long, device=self.device)

        logits = self.model(tokens, start_positions, request_ids, self.kv_cache)
        next_tokens = self._sample(logits[:, -1, :], requests)

        for request, token_id in zip(requests, next_tokens):
            request.generated_tokens.append(token_id)
            request.num_cached += 1

    # TODO: utilize padding or metadata passed to the transformer in order to
    # process mixed prefill / decode instead of processing independently
    def step(self) -> None:
        #  Run a prefill batch and a decode batch. Finish requests that hit EOS or their token limit.
        free_slots = deque()
        for i in range(len(self.processing_queue)):
            if not self.processing_queue[i]:
                free_slots.append(i)

        # admit waiting requests
        while self.curr_running_requests < self.engine_config.max_batch_size and self.waiting_queue:
            new_request = self.waiting_queue.popleft()
            if len(new_request.prompt) >= new_request.max_tokens:
                print("prompt too large")
                self.finish_request(new_request, FinishReason.ERROR)
                continue
            new_index = free_slots.popleft()
            self.kv_cache.add_request(new_request.id)
            self.processing_queue[new_index] = new_request
            self.curr_running_requests += 1

        # anything that needs prefill run prefill
        prefill_requests = []
        for request in self.processing_queue:
            if not request:
                continue
            if request.num_cached < len(request.prompt):
                prefill_requests.append(request)

        if prefill_requests:
            self.prefill(prefill_requests)

        self._process_finished_requests()

        decode_requests = []
        # run a full decode batch on all processed
        for request in self.processing_queue:
            if not request:
                continue
            if request.num_cached >= len(request.prompt):
                decode_requests.append(request)

        if decode_requests:
            self.decode(decode_requests)

        self._process_finished_requests()

    def run_generation_loop(self) -> None:
        while True:
            self.step()

    def _process_finished_requests(self) -> None:
        # finish requests that errored, hit EOS, or token limit
        for idx, request in enumerate(self.processing_queue):
            if not request:
                continue
            total_length = len(request.prompt) + len(request.generated_tokens)
            if (request.generated_tokens and request.generated_tokens[-1] == self.tokenizer.eos_id()
                    and not request.ignore_eos):
                self.finish_request(request, FinishReason.EOS)
            elif total_length >= request.max_tokens:
                self.finish_request(request, FinishReason.LENGTH)
            else:
                continue
            self.processing_queue[idx] = None
            self.curr_running_requests -= 1
