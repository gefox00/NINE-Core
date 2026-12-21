cmake_minimum_required(VERSION 3.24)
project(NINE-Core VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;89")
endif()

find_package(CUDAToolkit REQUIRED)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# 1. nine-probe: Native CUDA/C++20 Hardware Profiler
add_executable(nine-probe
    src/hardware/hw_profiler.cu
)
target_include_directories(nine-probe PRIVATE src)
target_link_libraries(nine-probe PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    dxgi
)

# 2. nine-analyze: Native C++20 GGUF Model Analyzer
add_executable(nine-analyze
    src/model/model_analyzer.cpp
)
target_include_directories(nine-analyze PRIVATE src)

# 3. nine-plan: Native C++20 Asymmetric Multi-GPU Execution Planner
add_executable(nine-plan
    src/planner/asymmetric_planner.cpp
)
target_include_directories(nine-plan PRIVATE src)

# 4. nine-kernel-bench: Custom SM86/SM89 CUDA Kernel Microbenchmark & Parity Suite
if(EXISTS "${CMAKE_SOURCE_DIR}/kernels/quantization/q4_g256_bench.cu")
    add_executable(nine-kernel-bench
        kernels/quantization/q4_g256_bench.cu
    )
    target_include_directories(nine-kernel-bench PRIVATE src kernels)
    target_link_libraries(nine-kernel-bench PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
endif()
