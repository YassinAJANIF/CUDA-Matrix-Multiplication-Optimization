#include "matmul.h"
#include <cstdlib>

template<int T>
__global__ void matmul_tiled(const float *a, const float *b, float *c, int n) {
    __shared__ float as[T][T], bs[T][T];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y*T+y, col = blockIdx.x*T+x;
    float sum = 0.0f;
    for (int base = 0; base < n; base += T) {
        // Cooperative, coalesced loads; zero-pad boundary tiles.
        as[y][x] = row<n && base+x<n ? a[(size_t)row*n+base+x] : 0.0f;
        bs[y][x] = base+y<n && col<n ? b[(size_t)(base+y)*n+col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; ++k)
            sum += as[y][k] * bs[k][x];
        // All threads must finish reading before overwriting shared memory.
        __syncthreads();
    }
    if (row<n && col<n) c[(size_t)row*n+col] = sum;
}

void launch_tiled(const float *a, const float *b, float *c, int n, int tile) {
    dim3 block(tile,tile), grid((n+tile-1)/tile,(n+tile-1)/tile);
    switch(tile) {
        case 8: matmul_tiled<8><<<grid,block>>>(a,b,c,n); break;
        case 16: matmul_tiled<16><<<grid,block>>>(a,b,c,n); break;
        case 32: matmul_tiled<32><<<grid,block>>>(a,b,c,n); break;
        default: std::abort();
    }
}
