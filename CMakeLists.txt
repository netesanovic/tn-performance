cmake_minimum_required(VERSION 3.20)
project(tn_performance LANGUAGES CXX)

set(TN_BLAS "OFF" CACHE STRING "CPU BLAS library for the BLAS-based CPU backends: OFF or OpenBLAS")
set_property(CACHE TN_BLAS PROPERTY STRINGS OFF OpenBLAS)
option(TN_ENABLE_CUDA "Build the GPU track (needs a CUDA toolkit)" OFF)
set(TN_CUDA_STANDARD 20 CACHE STRING "C++ standard of the .cu files (17 or 20; 20 needs nvcc 12 or newer)")
option(TN_NATIVE "Optimise for the CPU that compiles the code (-march=native)" ON)
option(TN_SANITIZE "Build with AddressSanitizer and UBSan (Linux)" OFF)
option(TN_SIMD_TRANSPOSE "ttgt-cpu: transpose 8x8 blocks in AVX-512 registers where the target has AVX-512" ON)
option(TN_PACK_DIRECT "direct-cpu: copy panels of B (ilj) or C (ijl) into contiguous strips, and transpose C (ilj)" ON)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
    message(FATAL_ERROR "GCC ${CMAKE_CXX_COMPILER_VERSION} is too old: this code needs C++20, i.e. GCC 10 or newer. "
                        "Load a newer GCC module and delete the build folder.")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" TN_BUILD_TYPE)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

# ---- Common part: driver, verification, baseline ----
add_executable(tn_bench
    src/main.cpp
    src/backends.cpp
    src/memory.cpp
    src/bench.cpp
    src/verify.cpp
    src/cpu/baseline.cpp
    src/cpu/direct_cpu.cpp
    src/tt_chain.cpp
)
target_include_directories(tn_bench PRIVATE src ${CMAKE_CURRENT_BINARY_DIR}/generated)
if(NOT TN_PACK_DIRECT)
    target_compile_definitions(tn_bench PRIVATE TN_UNPACKED_DIRECT)
endif()
target_link_libraries(tn_bench PRIVATE OpenMP::OpenMP_CXX)

set(TN_EXTRA_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tn_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    if(TN_NATIVE)
        target_compile_options(tn_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
        string(APPEND TN_EXTRA_FLAGS " -march=native")
    endif()
    if(MINGW)
        # MinGW-w64 does not align the stack of OpenMP worker threads to 32 or 64 bytes, but GCC assumes it for vector
        # locals (crash in unoptimised builds of direct-cpu). Let the assembler use unaligned vector moves instead.
        target_compile_options(tn_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wa,-muse-unaligned-vector-move>)
    endif()
    if(TN_SANITIZE)
        target_compile_options(tn_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined -fno-omit-frame-pointer -g>)
        target_link_options(tn_bench PRIVATE -fsanitize=address,undefined)
        string(APPEND TN_EXTRA_FLAGS " -fsanitize=address,undefined")
    endif()
endif()

# ---- CPU track: BLAS-based kernels ----
# Off by default, so a laptop without BLAS can build. Requested but missing: configuring stops (no silent fallback).
if(NOT TN_BLAS STREQUAL "OFF")
    if(NOT TN_BLAS STREQUAL "OpenBLAS")
        message(FATAL_ERROR "TN_BLAS must be OFF or OpenBLAS, not '${TN_BLAS}'")
    endif()
    set(BLA_VENDOR OpenBLAS)
    find_package(BLAS REQUIRED)
    # Prefer the cblas.h next to the library we link; blas.cpp checks that it is OpenBLAS's.
    list(GET BLAS_LIBRARIES 0 TN_BLAS_LIBRARY)
    get_filename_component(TN_BLAS_PREFIX "${TN_BLAS_LIBRARY}" DIRECTORY)
    get_filename_component(TN_BLAS_PREFIX "${TN_BLAS_PREFIX}" DIRECTORY)
    find_path(TN_CBLAS_INCLUDE cblas.h HINTS "${TN_BLAS_PREFIX}/include" PATH_SUFFIXES openblas REQUIRED)
    target_sources(tn_bench PRIVATE src/cpu/blas.cpp src/cpu/ttgt_cpu.cpp src/cpu/batched_cpu.cpp)
    target_include_directories(tn_bench PRIVATE ${TN_CBLAS_INCLUDE})
    target_link_libraries(tn_bench PRIVATE BLAS::BLAS)
    target_compile_definitions(tn_bench PRIVATE TN_HAVE_BLAS)
    if(NOT TN_SIMD_TRANSPOSE)
        target_compile_definitions(tn_bench PRIVATE TN_SCALAR_TRANSPOSE)
    endif()
    message(STATUS "tn_bench: BLAS ${TN_BLAS_LIBRARY}, cblas.h in ${TN_CBLAS_INCLUDE}")
endif()

# ---- GPU track (not yet tested on DelftBlue from this repository) ----
set(TN_CUDA_COMPILER "")
set(TN_CUDA_FLAGS "")
if(TN_ENABLE_CUDA)
    target_sources(tn_bench PRIVATE src/gpu/batched_gpu.cu src/gpu/ttgt_gpu.cu src/gpu/direct_gpu.cu)
    # Without an explicit architecture, nvcc compiles for an old default GPU and our kernels would run
    # just-in-time compiled, without any warning.
    if(NOT CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        message(FATAL_ERROR "Set the GPU architecture: -DCMAKE_CUDA_ARCHITECTURES=80 (A100) or 70 (V100S), "
                            "or the environment variable CUDAARCHS")
    endif()
    if(NOT CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER}) # same GCC for .cpp and .cu files
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set_target_properties(tn_bench PROPERTIES CUDA_STANDARD ${TN_CUDA_STANDARD} CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(tn_bench PRIVATE TN_HAVE_CUDA)
    target_link_libraries(tn_bench PRIVATE CUDA::cudart CUDA::cublas)
    add_executable(tn_gpu_stream src/tools/gpu_stream.cu)
    target_include_directories(tn_gpu_stream PRIVATE src)
    target_link_libraries(tn_gpu_stream PRIVATE CUDA::cudart CUDA::cublas)
    set_target_properties(tn_gpu_stream PROPERTIES
        CUDA_STANDARD ${TN_CUDA_STANDARD}
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF)

    set(TN_CUDA_COMPILER "nvcc ${CMAKE_CUDA_COMPILER_VERSION}")
    string(STRIP "C++${TN_CUDA_STANDARD} arch=${CMAKE_CUDA_ARCHITECTURES} ${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${TN_BUILD_TYPE}}"
           TN_CUDA_FLAGS)
endif()

# ---- Build information, recorded by --info and in every CSV row ----
# Fixed at configure time: re-run cmake after a commit (the SLURM build job always does).
set(TN_GIT_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --always --dirty --abbrev=10
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE TN_GIT_DESCRIBE OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TN_GIT_RESULT ERROR_QUIET)
    if(TN_GIT_RESULT EQUAL 0)
        set(TN_GIT_COMMIT ${TN_GIT_DESCRIBE})
    endif()
endif()
    if(TARGET tn_gpu_stream)
    target_compile_definitions(tn_gpu_stream PRIVATE TN_GIT_COMMIT="${TN_GIT_COMMIT}")
    endif()    
string(STRIP "${CMAKE_BUILD_TYPE}: ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${TN_BUILD_TYPE}}${TN_EXTRA_FLAGS}" TN_BUILD_FLAGS)
string(REGEX REPLACE " +" " " TN_BUILD_FLAGS "${TN_BUILD_FLAGS}")
string(REGEX REPLACE " +" " " TN_CUDA_FLAGS "${TN_CUDA_FLAGS}")
configure_file(src/build_info.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/generated/build_info.hpp @ONLY)
message(STATUS "tn_bench: commit ${TN_GIT_COMMIT}, flags '${TN_BUILD_FLAGS}', CUDA ${TN_ENABLE_CUDA}")
