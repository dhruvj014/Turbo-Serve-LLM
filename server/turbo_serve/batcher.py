import asyncio
import time
import logging
from typing import List, Optional
from dataclasses import dataclass
from .config import Config
from .kv_cache import KVCacheManager
# Engines will be imported dynamically or injected

logger = logging.getLogger(__name__)

@dataclass
class BatchedRequest:
    request_id: str
    prompt: str
    max_tokens: int
    temperature: float
    response_queue: asyncio.Queue # Queue to send tokens back to the gRPC handler
    created_at: float

class Batcher:
    """
    Dynamic batching system.
    Aggregates incoming requests into batches based on max_batch_size and max_delay.
    """
    def __init__(self, engine):
        self.engine = engine
        self.queue = asyncio.Queue()
        self.config = Config
        self.kv_cache = KVCacheManager()
        self._shutdown = False
        self._worker_task = None
    
    async def start(self):
        self._worker_task = asyncio.create_task(self._process_batches())
        logger.info("Batcher worker started")

    async def submit_request(self, request_id: str, prompt: str, max_tokens: int, temperature: float) -> asyncio.Queue:
        """
        Submit a request to the batcher. Returns a queue where tokens will be yielded.
        """
        response_queue = asyncio.Queue()
        req = BatchedRequest(
            request_id=request_id,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            response_queue=response_queue,
            created_at=time.time()
        )
        await self.queue.put(req)
        return response_queue

    async def _process_batches(self):
        while not self._shutdown:
            batch: List[BatchedRequest] = []
            
            # Wait for first item
            try:
                first_req = await self.queue.get()
                batch.append(first_req)
            except asyncio.CancelledError:
                break
            
            # Deadline for this batch
            start_time = time.time()
            deadline = start_time + (self.config.MAX_BATCH_DELAY_MS / 1000.0)
            
            # Try to fill batch
            while len(batch) < self.config.MAX_BATCH_SIZE:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                    
                try:
                    # Non-blocking check or short wait could be better, but wait_for is simple
                    req = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                    batch.append(req)
                except (asyncio.TimeoutError, asyncio.QueueEmpty):
                    break
            
            # Process batch
            if batch:
                # We spin up a task so we don't block the next batching cycle strictly, 
                # but for simple engines we might await.
                asyncio.create_task(self._run_inference(batch))
    
    async def _run_inference(self, batch: List[BatchedRequest]):
        """
        Delegates to the engine to generate tokens.
        """
        try:
            # Register with KV cache (simulation)
            for req in batch:
                self.kv_cache.allocate(req.request_id)

            # Call engine
            # Engine expected to yield (request_id, token, is_final) tuples or similar
            async for request_id, token, is_final in self.engine.generate_stream(batch):
                # Find the right queue - O(N) lookup here is simple for demo, 
                # could be optimized with a map
                target_req = next((r for r in batch if r.request_id == request_id), None)
                if target_req:
                    await target_req.response_queue.put((token, is_final))
            
        except Exception as e:
            logger.error(f"Error during inference batch: {e}", exc_info=True)
            # Send error to all
            for req in batch:
                await req.response_queue.put(e) # simplified error propagation
        finally:
            # Cleanup
            for req in batch:
                self.kv_cache.free(req.request_id)

    async def stop(self):
        self._shutdown = True
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
