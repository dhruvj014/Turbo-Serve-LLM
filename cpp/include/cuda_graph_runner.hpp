#pragma once
#include <vector>
#include <cuda_runtime.h>

class CudaGraphRunner {
public:
    CudaGraphRunner(int batch_size, int seq_len);
    ~CudaGraphRunner();
    
    // Capture the graph for the configured shape
    void capture();
    
    // Replay the captured graph
    float replay();
    
    // Run without graph for comparison
    float run_standard();

private:
    int batch_size_;
    int seq_len_;
    cudaGraph_t graph_;
    cudaGraphExec_t instance_;
    bool graph_created_;
    
    // Dummy pointers for the kernel
    float* d_input_;
    float* d_output_;
    cudaStream_t stream_;
};
