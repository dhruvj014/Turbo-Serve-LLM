#include "kv_cache_kernels.hpp"
#include <cuda_runtime.h>

__global__ void copy_kernel(float *src, float *dst, int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < size) {
    dst[tid] = src[tid];
  }
}

void launch_kv_cache_copy_kernel(float *src, float *dst, int size,
                                 cudaStream_t stream) {
  int blockSize = 256;
  int gridSize = (size + blockSize - 1) / blockSize;
  copy_kernel<<<gridSize, blockSize, 0, stream>>>(src, dst, size);
}
