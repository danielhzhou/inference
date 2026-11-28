import torch
import torch.nn.functional as F
import json
import time
from transformers import AutoTokenizer

from models.loader import load_model

from engine.paged_kv_cache import PagedKVCache
from engine.config import EngineConfig
from engine.device import choose_device
from engine.device import synchronize_helper

if __name__ == "__main__":
    model_dtype = torch.float16
    device = choose_device()
    model, model_config = load_model("./llama-2-7b", device, model_dtype, checkpoint_ignore_keys={"rope.freqs"})

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
    engine_config = EngineConfig()
 
    kv_cache = PagedKVCache(model_config, device, model_dtype)

    input_tokens = tokenizer("hello", return_tensors="pt")["input_ids"].to(device)
    B, prompt_length = input_tokens.shape
    request_id = 0
    kv_cache.add_request(request_id)

    synchronize_helper(device)
    start = time.perf_counter()

    # batched prefill
    tokens_processed = 0
    request_ids = [request_id]
    start_positions = [tokens_processed]
    while tokens_processed < prompt_length:
        start_positions = [tokens_processed]
        remaining_tokens = prompt_length - tokens_processed
        chunk_size = min(engine_config.prefill_chunk_size, remaining_tokens)
        chunk = input_tokens[:, tokens_processed:tokens_processed + chunk_size]

        logits = model(chunk, start_positions, request_ids, kv_cache)

        tokens_processed += chunk_size

    logits = logits[:, -1, :]
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    generated = torch.cat((input_tokens, next_token), dim=1)

    start_positions = [prompt_length]
    req_ids = [request_id]

    max_tokens = 10
    # alr generated 1 token
    for _ in range(max_tokens - 1):
        logits = model(next_token, start_positions, req_ids, kv_cache)
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated = torch.cat((generated, next_token), dim=1)

        start_positions[0] += 1

    synchronize_helper(device)
    end = time.perf_counter()

    print(f"KV cache: {end - start:.3f} seconds")
    print(f"Tokens/sec: {max_tokens / (end - start):.2f}")

    text = tokenizer.decode(generated[0].cpu())
    print(text)
