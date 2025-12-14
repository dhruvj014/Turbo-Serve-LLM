import asyncio
import logging
import grpc
from concurrent import futures
import time

# Import pb2 modules. 
# NOTE: In a fresh checkout, these must be generated using `python -m grpc_tools.protoc ...`
# The try/except block handles the IDE state before generation.
try:
    from .schemas import llm_pb2
    from .schemas import llm_pb2_grpc
except ImportError:
    # Fallback / Mock for when protos aren't generated yet so the file is valid python
    sys_model = "mock"
    llm_pb2 = None
    llm_pb2_grpc = None

from .config import Config
from .logging_config import setup_logging
from .batcher import Batcher
from .models.vllm_engine import VLLMEngine
from .models.tensorrt_engine import TensorRTEngine
from .instrumentation.metrics import METRICS

setup_logging()
logger = logging.getLogger(__name__)

class LLMService(llm_pb2_grpc.LLMServiceServicer if llm_pb2_grpc else object):
    def __init__(self, batcher):
        self.batcher = batcher

    async def GenerateStream(self, request, context):
        request_id = request.request_id or f"req_{int(time.time()*1000)}"
        logger.info(f"Received request {request_id} for model {request.model_name}")
        
        # Instrumentation
        METRICS['requests_total'].labels(model=request.model_name, engine=Config.DEFAULT_ENGINE).inc()
        start_time = time.time()
        
        try:
            # Submit to batcher
            response_queue = await self.batcher.submit_request(
                request_id=request_id,
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature
            )
            
            # Stream results
            generated_tokens = 0
            while True:
                item = await response_queue.get()
                if isinstance(item, Exception):
                    raise item
                
                token, is_final = item
                if token:
                    generated_tokens += 1
                    yield llm_pb2.TokenChunk(
                        request_id=request_id,
                        token=token,
                        is_final=is_final
                    )
                
                if is_final:
                    break
            
            # Record metrics
            latency = time.time() - start_time
            METRICS['latency_seconds'].labels(model=request.model_name).observe(latency)
            METRICS['tokens_generated'].labels(model=request.model_name).inc(generated_tokens)

        except Exception as e:
            logger.error(f"Error processing {request_id}: {e}", exc_info=True)
            METRICS['errors_total'].labels(type="runtime").inc()
            context.abort(grpc.StatusCode.INTERNAL, str(e))

async def serve():
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
    
    # Initialize Engine
    if Config.DEFAULT_ENGINE == "tensorrt":
        engine = TensorRTEngine(Config.MODEL_NAME)
    else:
        engine = VLLMEngine(Config.MODEL_NAME)
    engine.initialize()
    
    # Initialize Batcher
    batcher = Batcher(engine)
    await batcher.start()
    
    # Register Service
    if llm_pb2_grpc:
        llm_pb2_grpc.add_LLMServiceServicer_to_server(LLMService(batcher), server)
    else:
        logger.error("Proto bindings not found. Run calling `python -m grpc_tools.protoc ...`")
        return

    listen_addr = f"[::]:{Config.GRPC_PORT}"
    server.add_insecure_port(listen_addr)
    logger.info(f"Starting gRPC server on {listen_addr}")
    
    await server.start()
    try:
        await server.wait_for_termination()
    finally:
        await batcher.stop()

if __name__ == "__main__":
    asyncio.run(serve())
