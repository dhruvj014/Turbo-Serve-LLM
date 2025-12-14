# TurboServe LLM Inference Server

A high-performance production-reference style LLM inference server demonstrating gRPC streaming, request batching, KV cache management, and CUDA Graph integration.

## Features

- **High Performance**: gRPC streaming with dynamic request batching.
- **Engine Support**: Pluggable architecture supporting vLLM and TensorRT-LLM (with mocked fallbacks for portable demos).
- **Optimization**: Custom C++/CUDA backend for CUDA Graph capture/replay and KV cache kernels.
- **Observability**: Built-in Prometheus metrics and Grafana dashboards.
- **Reliability**: Fault injection simulation and exponential backoff retry policies.

## Project Structure

- `server/`: Python control plane, gRPC service, batching logic.
- `cpp/`: C++ backend, CUDA kernels, and pybind11 bindings.
- `deploy/`: Observability stack (Prometheus/Grafana).
- `scripts/`: Utilities for load testing and execution.

## Quick Start

### 1. Environment Setup

Prerequisites:
- NVIDIA GPU with CUDA Toolkit installed
- Python 3.11+
- CMake 3.18+

```bash
# Initialize Python Virtual Environment
python -m venv server/.venv
source server/.venv/bin/activate  # Windows: server\.venv\Scripts\activate

# Install dependencies
pip install -r server/requirements.txt
```

### 2. Build C++ Backend

```bash
cd cpp
mkdir build
cd build
cmake ..
make  # Windows: cmake --build . --config Release
cd ../..
```
*Note: The CMake config attempts to copy the compiled extension to `server/turbo_serve/cuda_graphs/`.*

### 3. Run Server

```bash
# Generate gRPC Stubs and start server
bash scripts/run_server.sh
# Windows:
# python -m grpc_tools.protoc -I server/ --python_out=server/ --grpc_python_out=server/ server/turbo_serve/schemas/llm.proto
# python -m turbo_serve.grpc_server
```

### 4. Run Load Test

```bash
python scripts/run_load_test.py --concurrency 10 --requests 100
```
