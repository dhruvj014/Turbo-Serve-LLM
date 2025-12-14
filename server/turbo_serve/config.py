import os

class Config:
    # Server settings
    GRPC_PORT = int(os.getenv("GRPC_PORT", "50051"))
    HTTP_PORT = int(os.getenv("HTTP_PORT", "8000"))
    
    # Engine settings
    DEFAULT_ENGINE = os.getenv("DEFAULT_ENGINE", "vllm") # "vllm" or "tensorrt"
    MODEL_NAME = os.getenv("MODEL_NAME", "facebook/opt-125m") # Small model for demo
    
    # Batcher settings
    MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "128"))
    MAX_BATCH_DELAY_MS = float(os.getenv("MAX_BATCH_DELAY_MS", "10.0"))
    
    # Hardware
    DEVICE = "cuda"
    
    # Instrumentation
    ENABLE_METRICS = True
    FAULT_INJECTION_RATE = float(os.getenv("FAULT_INJECTION_RATE", "0.0"))
    LATENCY_SPIKE_MS = int(os.getenv("LATENCY_SPIKE_MS", "0"))
