# Tensor contraction benchmarks

C++20 code for the WI4049TU final project. This folder is self-contained and is the source-code archive to submit.

## Layout

- `CMakeLists.txt`: build configuration
- `src/`: C++ and CUDA sources
- `slurm/`, `scripts/`, `results/`: job scripts, plotting scripts and raw measurements (added when needed)

## Build and run

Run these from this folder:

```bash
cmake -S . -B build
cmake --build build
./build/tn_bench --info
```

| Option | Default | Meaning |
|---|---|---|
| `TN_ENABLE_CUDA` | `OFF` | Build the GPU track |
| `TN_NATIVE` | `ON` | Use `-march=native`. Build on the node type you measure on. |
| `TN_SANITIZE` | `OFF` | AddressSanitizer and UBSan (Linux) |

Example: `cmake -S . -B build-gpu -DTN_ENABLE_CUDA=ON`

## DelftBlue

TODO: module list and job scripts, once tested on DelftBlue.
