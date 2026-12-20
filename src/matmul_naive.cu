#include "matmul.h"

__global__ void matmul_naive(const float *a, const float *b, float *c, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k)
        sum += a[(size_t)row*n+k] * b[(size_t)k*n+col];
    c[(size_t)row*n+col] = sum;
}

void launch_naive(const float *a, const float *b, float *c, int n) {
    dim3 block(16,16), grid((n+15)/16,(n+15)/16);
    matmul_naive<<<grid,block>>>(a,b,c,n);
}
