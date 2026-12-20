# CUDA Matrix Multiplication Optimization

An educational GPU programming project comparing naive and shared-memory tiled matrix multiplication in CUDA C (FP32). The goal is to explore data reuse, coalesced accesses and the trade-offs between tile size and GPU occupancy.

**CUDA · C-style kernels · NVIDIA GPU · Shared memory · Performance profiling**

## How it works

Both kernels compute square row-major matrices, C = A × B.

```mermaid
flowchart LR
  A["Global memory: A, B"] --> N["Naive kernel"]
  A --> S["Cooperative tile loads"]
  S --> M["Shared memory"]
  M --> T["Tiled kernel"]
  N --> C["Output C"]
  T --> C
```

| Kernel | Strategy |
| --- | --- |
| Naive | One thread per output; direct global-memory loads |
| Tiled | Cooperative loads into shared memory; reuse across threads |
| Tile sizes | 8×8, 16×16, 32×32 |
| Boundaries | Zero-padding for partial tiles |

For a full tile of width T, the tiled algorithm reduces logical input loads from 2T³ to 2T² per tile phase. This is a theoretical source-level comparison, not measured DRAM traffic or speedup.

## Build and run

Requires an NVIDIA GPU, compatible driver, CUDA Toolkit (nvcc), a supported host C++ compiler and Make. CUDA kernels use C-style syntax with CUDA C++ templates for tile specialization.

```bash
git clone https://github.com/YassinAJANIF/CUDA-Matrix-Multiplication-Optimization.git
cd CUDA-Matrix-Multiplication-Optimization
make
./matmul 1024 16 20
make test
```

Optional architecture selection (example for A100):
```bash
make clean
make ARCH=-arch=sm_80
```

Arguments: matrix dimension, tile width, timing repetitions. The program prints a CSV row with N, tile, naive and tiled milliseconds, naive and tiled GFLOP/s, speedup and relative L2 error.

## Benchmarking

```bash
bash benchmarks/benchmark.sh
python -m pip install matplotlib
python benchmarks/plot_results.py
```

The script generates CSV and plots in results/. CUDA events measure average kernel execution intervals after warm-up, excluding allocations and host-device copies. GFLOP/s uses the conventional 2N³ operation count. Speedup = naive time / tiled time.

Validation compares both GPU outputs and checks an independent double-precision CPU reference (all entries for N ≤ 128, sampled entries for larger matrices). Tests include non-multiple tile sizes.

## Profiling

```bash
ncu --section MemoryWorkloadAnalysis ./matmul 1024 16 1
nsys profile --trace=cuda -o matmul_profile ./matmul 1024 16 10
compute-sanitizer --tool memcheck ./matmul 65 32 1
```

See [optimization notes](docs/optimization.md) for shared-memory sizing, synchronization, occupancy and profiling caveats.

## Repository layout

```text
.
├── Makefile
├── include/matmul.h
├── src/
│   ├── main.cu
│   ├── matmul_naive.cu
│   └── matmul_tiled.cu
├── benchmarks/
│   ├── benchmark.sh
│   └── plot_results.py
└── docs/optimization.md
```

## Status

Initial educational implementation. GPU compilation, numerical tests and performance measurements still need to be run on CUDA-capable hardware. No experimental speedups are claimed. This is not a replacement for production GEMM libraries such as cuBLAS.
