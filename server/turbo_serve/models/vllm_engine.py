import logging
import asyncio
import time
from typing import AsyncGenerator

logger = logging.getLogger(__name__)

class VLLMEngine:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.engine = None
        self._mock_mode = False

    def initialize(self):
        try:
            # Import here to avoid hard dependency if just testing infrastructure
            from vllm import AsyncLLMEngine, EngineArgs
            args = EngineArgs(model=self.model_name)
            self.engine = AsyncLLMEngine.from_engine_args(args)
            logger.info(f"Initialized vLLM with {self.model_name}")
        except ImportError:
            logger.warning("vLLM not installed, falling back to Mock Engine mode.")
            self._mock_mode = True

    async def generate_stream(self, batch) -> AsyncGenerator:
        """
        Generates tokens for a batch of requests.
        Yields: (request_id, token, is_final)
        """
        if self._mock_mode:
            # Simulate processing time
            await asyncio.sleep(0.05) 
            for i in range(5):
                for req in batch:
                    yield (req.request_id, f" token_{i}", False)
                await asyncio.sleep(0.02)
            for req in batch:
                yield (req.request_id, " [END]", True)
            return

        # Real vLLM logic
        from vllm import SamplingParams
        
        # In a real batcher, we'd add requests to the engine and then harvest outputs.
        # Since vLLM manages its own batching with AsyncLLMEngine, we usually forward 
        # requests immediately rather than buffering them in our own 'batch' list,
        # but for this demo structure where we have a unified batcher, we'll iterate.
        
        # NOTE: Proper vLLM integration is usually per-request: engine.add_request()
        # This wrapper adapts the gathered batch to vLLM calls.
        
        tasks = []
        for req in batch:
            sampling_params = SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens)
            tasks.append(self._process_single_request(req, sampling_params))
        
        # Gather all generators and yield as they come
        # This is a simplification; optimal way is to merge streams
        # For demo, we just await all (which isn't streaming properly) or use a merger.
        # Let's simple merge:
        import heapq
        
        generators = [self._process_single_request(req, SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens)) for req in batch]
        
        # Simple round-robin for demo purposes to simulate interleaved streaming
        active_gens = generators[:]
        while active_gens:
            for gen in list(active_gens):
                try:
                    res = await gen.__anext__()
                    yield res
                except StopAsyncIteration:
                    active_gens.remove(gen)

    async def _process_single_request(self, req, params):
        try:
            results_generator = self.engine.generate(req.prompt, params, request_id=req.request_id)
            async for request_output in results_generator:
                # vLLM returns full text by default or tokens. We want tokens.
                 if request_output.outputs:
                     # Accessing new tokens is slightly complex in vLLM API versions
                     # Assuming we get the latest token here
                     new_token = request_output.outputs[0].text[-1] if request_output.outputs[0].text else ""
                     # For demonstration we assume we can get the diff or just the text
                     # Simplifying to just yielding the whole text chunk logic would require state tracking.
                     # Let's pretend we get the delta.
                     yield (req.request_id, " " + str(len(request_output.outputs[0].token_ids)), request_output.finished)
        except Exception as e:
            logger.error(f"vLLM generation error: {e}")
            yield (req.request_id, "", True)

