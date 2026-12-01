import time

from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine
from engine.request import InferenceRequest
from utils.platform import synchronize_helper

if __name__ == "__main__":
    engine = InferenceEngine("./llama-2-7b", EngineConfig())

    prompt = [engine.tokenizer.bos_id()] + engine.tokenizer.encode("hello")
    max_tokens = 10
    request = InferenceRequest(prompt=prompt, max_tokens=len(prompt) + max_tokens, id=0, generated_tokens=[])
    engine.add_request(request)

    synchronize_helper(engine.device)
    start = time.perf_counter()

    while engine.has_unfinished_requests():
        engine.step()

    synchronize_helper(engine.device)
    end = time.perf_counter()

    print(f"KV cache: {end - start:.3f} seconds")
    print(f"Tokens/sec: {len(request.generated_tokens) / (end - start):.2f}")

    text = engine.tokenizer.decode(prompt + request.generated_tokens)
    print(text)
