#include "cuda_graph_runner.hpp"
#include "kv_cache_kernels.hpp"
#include <pybind11/pybind11.h>


namespace py = pybind11;

PYBIND11_MODULE(turbo_serve_backend, m) {
  m.doc() = "TurboServe C++ Backend with CUDA Graphs and Custom Kernels";

  py::class_<CudaGraphRunner>(m, "CudaGraphRunner")
      .def(py::init<int, int>(), py::arg("batch_size"), py::arg("seq_len"))
      .def("capture", &CudaGraphRunner::capture, "Capture the CUDA Graph")
      .def("replay", &CudaGraphRunner::replay,
           "Replay the CUDA Graph, returning execution time in ms")
      .def("run_standard", &CudaGraphRunner::run_standard,
           "Run without graph, returning execution time in ms");

  m.def(
      "kv_cache_op",
      [](int size) {
        // Just a stub wrapper to show connectivity
        // In real code we'd need pointers from python (via buffer protocol)
        return 0.0f;
      },
      "Stub for KV cache op");
}
