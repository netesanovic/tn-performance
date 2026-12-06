# Source this file inside GPU SLURM scripts (do not execute directly).
module purge
module load 2026
module load gpu compilers
module load cuda/12.9 gcc/13.4.0 cmake/3.31.11

CXX_BIN="$(which g++)"
# Switch TN_CUDA_STANDARD to 20 if your C++20 nvcc test passed.
export TN_CMAKE_OPTIONS="-DCMAKE_CXX_COMPILER=${CXX_BIN} -DCMAKE_CUDA_HOST_COMPILER=${CXX_BIN} -DTN_ENABLE_CUDA=ON -DTN_CUDA_STANDARD=17"
