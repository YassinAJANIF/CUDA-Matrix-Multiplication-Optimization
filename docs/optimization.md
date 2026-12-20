# Optimization notes

Both kernels compute square row-major FP32 C = A B, with one output per thread.
The naive kernel uses a 16x16 block. The tiled kernel supports 8, 16 and 32.

For a full T x T output tile and T reduction steps, naive source-level loads
are 2T^3 input elements, versus 2T^2 cooperative global loads for the tiled
kernel. Each loaded input is reused T times through shared memory. This is
a logical load-count comparison, not a measured DRAM traffic reduction:
hardware caches, broadcasts and coalescing affect actual traffic.

Shared memory use is 2*T*T*4 bytes per block (512 B, 2 KiB, 8 KiB).
Thread counts are 64, 256 and 1024. Larger tiles can increase reuse but
reduce occupancy or scheduling flexibility. The accumulator is a scalar
that the compiler may keep in a register. Both barriers are necessary;
out-of-range threads participate and load zeros rather than returning early.

## Profiling
Run from the root after make:
```bash
ncu --section MemoryWorkloadAnalysis --section Occupancy ./matmul 1024 16 1
nsys profile --trace=cuda -o matmul_profile ./matmul 1024 16 10
compute-sanitizer --tool memcheck ./matmul 65 32 1
compute-sanitizer --tool racecheck ./matmul 65 32 1
```
Profiler availability and permissions depend on the machine. Profiling
overhead changes timing; use unprofiled runs for speedup. Compare global
load requests, DRAM traffic, shared-memory activity and achieved occupancy.
The benchmark excludes allocation and host/device transfers, but event
timing includes any gaps between launches. Report GPU, toolkit, flags,
matrix size, repetitions and variability. No measured results are supplied.
