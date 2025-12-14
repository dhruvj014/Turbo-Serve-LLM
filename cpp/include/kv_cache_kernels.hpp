#pragma once

void launch_kv_cache_copy_kernel(float* src, float* dst, int size, cudaStream_t stream);
