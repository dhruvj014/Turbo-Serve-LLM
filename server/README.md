# TurboServe Python Server

The control plane for the inference server.

## Components

- **gRPC Server**: Handles `GenerateStream` requests.
- **Batcher**: Aggregates requests into batches to maximize GPU throughput.
- **Engines**:
  - `vllm_engine.py`: Wrapper for vLLM library.
  - `tensorrt_engine.py`: Wrapper for TensorRT-LLM.
- **Instrumentation**: Prometheus metrics and Fault injection.

## Setup

1. Install requirements: `pip install -r requirements.txt`
2. Generate Protos:
   ```bash
   python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. turbo_serve/schemas/llm.proto
   ```

## Configuration

Settings in `turbo_serve/config.py` can be controlled via environment variables:
- `DEFAULT_ENGINE`: `vllm` or `tensorrt`
- `MAX_BATCH_SIZE`: Default 128
- `FAULT_INJECTION_RATE`: 0.0 to 1.0
