#include "cuda_graph_runner.hpp"
#include <iostream>
#include <chrono>

// Thread block size
#define BLOCK_SIZE 256

// Simple dummy kernel to simulate decode work (matrix-vector-ish load simulation)
__global__ void decode_kernel_simulation(float* input, float* output, int size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size) {
        float val = input[tid];
        // Synethetic work: some math
        for (int i = 0; i < 50; ++i) {
            val = val * 1.0001f + 0.001f;
        }
        output[tid] = val;
    }
}

CudaGraphRunner::CudaGraphRunner(int batch_size, int seq_len) 
    : batch_size_(batch_size), seq_len_(seq_len), graph_created_(false) {
    
    size_t data_size = batch_size * seq_len * sizeof(float);
    cudaMalloc(&d_input_, data_size);
    cudaMalloc(&d_output_, data_size);
    cudaStreamCreate(&stream_);
}

CudaGraphRunner::~CudaGraphRunner() {
    cudaFree(d_input_);
    cudaFree(d_output_);
    if (graph_created_) {
        cudaGraphExecDestroy(instance_);
        cudaGraphDestroy(graph_);
    }
    cudaStreamDestroy(stream_);
}

void CudaGraphRunner::capture() {
    if (graph_created_) return;
    
    int size = batch_size_ * seq_len_;
    dim3 block(BLOCK_SIZE);
    dim3 grid((size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    // Start capture
    cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);
    
    // Launch kernel(s) to be captured
    // In a real LLM, this would be the entire attention + MLP block sequence
    for(int i=0; i<10; i++) {
        decode_kernel_simulation<<<grid, block, 0, stream_>>>(d_input_, d_output_, size);
    }
    
    cudaStreamEndCapture(stream_, &graph_);
    cudaGraphInstantiate(&instance_, graph_, NULL, NULL, 0);
    graph_created_ = true;
}

float CudaGraphRunner::replay() {
    if (!graph_created_) {
        capture();
    }
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start, stream_);
    cudaGraphLaunch(instance_, stream_);
    cudaEventRecord(stop, stream_);
    
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

float CudaGraphRunner::run_standard() {
    int size = batch_size_ * seq_len_;
    dim3 block(BLOCK_SIZE);
    dim3 grid((size + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start, stream_);
    
    // Same sequence as capture
    for(int i=0; i<10; i++) {
        decode_kernel_simulation<<<grid, block, 0, stream_>>>(d_input_, d_output_, size);
    }
    
    cudaEventRecord(stop, stream_);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}
