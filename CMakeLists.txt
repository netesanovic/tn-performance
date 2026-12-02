cmake_minimum_required(VERSION 3.20)
project(tn_performance LANGUAGES CXX)

option(TN_ENABLE_CUDA "Build the GPU track (needs a CUDA toolkit)" OFF)
option(TN_NATIVE "Optimise for the CPU that compiles the code (-march=native)" ON)
option(TN_SANITIZE "Build with AddressSanitizer and UBSan (Linux)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

# Add new .cpp files here.
add_executable(tn_bench
    src/main.cpp
)
target_link_libraries(tn_bench PRIVATE OpenMP::OpenMP_CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tn_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
    if(TN_NATIVE)
        target_compile_options(tn_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
    if(TN_SANITIZE)
        target_compile_options(tn_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined -fno-omit-frame-pointer -g>)
        target_link_options(tn_bench PRIVATE -fsanitize=address,undefined)
    endif()
endif()

# BLAS is not needed yet. Add find_package(BLAS REQUIRED) together with ttgt_cpu.cpp.

if(TN_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set_target_properties(tn_bench PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(tn_bench PRIVATE TN_HAVE_CUDA)
    target_link_libraries(tn_bench PRIVATE CUDA::cudart CUDA::cublas)
    # Add .cu files here: target_sources(tn_bench PRIVATE src/ttgt_gpu.cu ...)
endif()
