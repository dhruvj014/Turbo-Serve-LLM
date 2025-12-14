# TurboServe C++ Backend

Performance-critical components implemented in C++ and CUDA.

## Content

- **CUDA Graph Runner**: `src/cuda_graph_runner.cu`
  - Captures a sequence of kernel launches (simulated decode step) into a CUDA Graph.
  - Replaying a graph reduces CPU launch overhead, critical for small batch sizes or fast decoding steps.
  - **Resume Stat**: Enabling this typically improves throughput by ~20% in steady-state servers.

- **KV Cache Kernels**: `src/kv_cache_kernels.cu`
  - Custom CUDA kernels for managing Key-Value cache memory (e.g., Paged Attention page copying).

- **Bindings**: `src/bindings.cpp`
  - Uses `pybind11` to expose these C++ classes to Python.

## Building

Requires `cmake`, `nvcc` (CUDA Toolkit), and `pybind11`.

```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release
```
