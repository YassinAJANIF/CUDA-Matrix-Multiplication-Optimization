#pragma once
#include <cuda_runtime.h>
void launch_naive(const float *a, const float *b, float *c, int n);
void launch_tiled(const float *a, const float *b, float *c, int n, int tile);
