#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
make
mkdir -p results
echo 'n,tile,naive_ms,tiled_ms,naive_gflops,tiled_gflops,speedup,relative_l2' > results/benchmark.csv
for n in 256 512 1024 2048; do
    for tile in 8 16 32; do
        ./matmul "$n" "$tile" 20 >> results/benchmark.csv
    done
done
