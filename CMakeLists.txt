cmake_minimum_required(VERSION 3.24)
project(hnsw_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# Fetch FAISS as in-project dependency
include(FetchContent)
FetchContent_Declare(
    faiss
    GIT_REPOSITORY https://github.com/facebookresearch/faiss.git
    GIT_TAG        v1.9.0
    GIT_SHALLOW    TRUE
)

# Configure FAISS before it is built (CPU-only, no Python, no extras)
set(FAISS_ENABLE_GPU OFF CACHE BOOL "Disable GPU" FORCE)
set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "Disable Python bindings" FORCE)
set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "Disable demos/benchs" FORCE)
set(FAISS_ENABLE_MKL OFF CACHE BOOL "Use OpenBLAS instead of MKL" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "Disable tests" FORCE)
set(FAISS_OPT_LEVEL "generic" CACHE STRING "SIMD level: generic, avx2, avx512" FORCE)
# Hint for BLAS: OpenBLAS is common on Linux (apt install libopenblas-dev)
if(NOT BLA_VENDOR)
    set(BLA_VENDOR "OpenBLAS" CACHE STRING "BLAS vendor" FORCE)
endif()

FetchContent_MakeAvailable(faiss)

add_executable(hnsw_benchmark src/benchmark.cpp)
target_link_libraries(hnsw_benchmark PRIVATE faiss)
