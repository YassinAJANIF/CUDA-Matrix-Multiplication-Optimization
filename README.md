# CUDA Matrix Multiplication Optimization

This project explores how to optimize matrix multiplication on a GPU using CUDA and shared memory.

The idea is to compare a simple CUDA kernel with a tiled version and see how tiling affects execution time.

## Implementations

- **Naive kernel:** each thread computes one element of the output matrix using global memory.
- **Tiled kernel:** threads load small blocks of the input matrices into shared memory and reuse them during the computation.

The tiled version supports three tile sizes: 8×8, 16×16 and 32×32.

## Project structure

```text
src/
    main.cu
    matmul_naive.cu
    matmul_tiled.cu
include/
    matmul.h
benchmarks/
    benchmark.sh
    plot_results.py
Makefile
```

## Compilation and execution

You need an NVIDIA GPU, the CUDA Toolkit and Make.

```bash
make
./matmul 1024 16 20
```

Here, 1024 is the matrix size, 16 is the tile size and 20 is the number of repetitions.

To run the numerical tests:

```bash
make test
```

## Performance comparison

Run the benchmark for different matrix and tile sizes:

```bash
bash benchmarks/benchmark.sh
```

The program measures execution time, GFLOP/s and speedup using CUDA events. It also checks the numerical results.

To plot the results (requires Matplotlib):

```bash
python benchmarks/plot_results.py
```

You can also use NVIDIA Nsight Compute to study memory accesses:

```bash
ncu --section MemoryWorkloadAnalysis ./matmul 1024 16 1
```

More details are available in the [optimization notes](docs/optimization.md).

## Status

The code is ready for initial GPU testing. Compilation, validation and performance measurements have not yet been verified on a GPU.
