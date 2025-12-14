cmake_minimum_required(VERSION 3.18)
project(turbo_serve_backend LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find packages
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
# Assuming pybind11 is installed via pip or system, we might need a hint or use FetchContent if not found.
# For simplicity, we assume `find_package(pybind11)` works (common in conda/pip envs with cmake support).
find_package(pybind11 CONFIG)
if(NOT pybind11_FOUND)
    # Fallback or error message
    message(STATUS "pybind11 not found via config, attempting strict find...")
    # In a real setup we might include it directly
endif()

find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

# CUDA Graph Runner and Kernels
add_library(turbo_serve_backend SHARED
    src/bindings.cpp
    src/cuda_graph_runner.cu
    src/kv_cache_kernels.cu
)

# Link dependencies
# Note: tensorrt_llm would be linked here in a real deployment
target_link_libraries(turbo_serve_backend PRIVATE
    pybind11::module
    CUDA::cudart
    CUDA::cuda_driver
)

# Output directory for the extension to be importable
# On Windows, it creates a .pyd file. On Linux .so
set_target_properties(turbo_serve_backend PROPERTIES
    PREFIX ""
    OUTPUT_NAME "turbo_serve_backend"
)

# Copy the built library to the python source tree
add_custom_command(TARGET turbo_serve_backend POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:turbo_serve_backend>
    ${CMAKE_SOURCE_DIR}/../server/turbo_serve/cuda_graphs/$<TARGET_FILE_NAME:turbo_serve_backend>
)
