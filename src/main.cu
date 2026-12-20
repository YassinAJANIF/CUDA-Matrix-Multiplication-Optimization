#include "matmul.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <climits>

#define CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
    fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
    exit(EXIT_FAILURE); } } while(0)

static int positive(const char *s, int max) {
    char *end=nullptr;
    long v=strtol(s,&end,10);
    if (!*s || *end || v<1 || v>max) {
        fprintf(stderr,"Invalid argument: %s\n",s); exit(EXIT_FAILURE);
    }
    return (int)v;
}

static float measure(const float *a,const float *b,float *c,int n,int tile,int repeats) {
    auto launch=[&](){ if(tile) launch_tiled(a,b,c,n,tile); else launch_naive(a,b,c,n); };
    for(int i=0;i<3;++i) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    cudaEvent_t start,stop;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    CUDA(cudaEventRecord(start));
    for(int i=0;i<repeats;++i) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
    float ms=0;
    CUDA(cudaEventElapsedTime(&ms,start,stop));
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    return ms/repeats;
}

int main(int argc,char **argv) {
    if(argc>4) { fprintf(stderr,"Usage: %s [N] [tile:8|16|32] [repeats]\n",argv[0]); return 1; }
    int n=argc>1?positive(argv[1],16384):1024;
    int tile=argc>2?positive(argv[2],32):16;
    int repeats=argc>3?positive(argv[3],10000):20;
    if(tile!=8 && tile!=16 && tile!=32) { fprintf(stderr,"Tile must be 8, 16 or 32\n"); return 1; }
    int dev; cudaDeviceProp prop;
    CUDA(cudaGetDevice(&dev)); CUDA(cudaGetDeviceProperties(&prop,dev));
    if(tile*tile>prop.maxThreadsPerBlock || tile>prop.maxThreadsDim[0] ||
       tile>prop.maxThreadsDim[1] || 2*tile*tile*sizeof(float)>prop.sharedMemPerBlock) {
        fprintf(stderr,"Unsupported tile on this GPU\n"); return 1;
    }
    fprintf(stderr,"GPU: %s\n",prop.name);
    size_t count=(size_t)n*n, bytes=count*sizeof(float);
    std::vector<float> a(count),b(count),ref(count),out(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for(size_t i=0;i<count;++i) { a[i]=dist(rng); b[i]=dist(rng); }
    float *da,*db,*dc;
    CUDA(cudaMalloc(&da,bytes)); CUDA(cudaMalloc(&db,bytes)); CUDA(cudaMalloc(&dc,bytes));
    CUDA(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice));
    float naive=measure(da,db,dc,n,0,repeats);
    CUDA(cudaMemcpy(ref.data(),dc,bytes,cudaMemcpyDeviceToHost));
    float tiled=measure(da,db,dc,n,tile,repeats);
    CUDA(cudaMemcpy(out.data(),dc,bytes,cudaMemcpyDeviceToHost));
    double err2=0,ref2=0,maxerr=0;
    bool ok=true;
    for(size_t i=0;i<count;++i) {
        double d=(double)out[i]-ref[i];
        if(!std::isfinite(d)) ok=false;
        err2+=d*d; ref2+=(double)ref[i]*ref[i];
        maxerr=std::max(maxerr,std::abs(d));
    }
    double rel=std::sqrt(err2/std::max(ref2,1e-30));
    ok=ok && rel<=1e-4;
    // Independent double-precision CPU reference: full for small cases, sampled otherwise.
    size_t samples=n<=128?count:std::min(count,(size_t)256);
    double cpu_max=0;
    for(size_t s=0;s<samples;++s) {
        size_t idx=n<=128?s:(size_t)(rng())%count;
        size_t row=idx/n,col=idx%n;
        double expected=0, scale=0;
        for(int k=0;k<n;++k) {
            double p=(double)a[row*n+k]*b[(size_t)k*n+col];
            expected+=p; scale+=std::abs(p);
        }
        double e=std::max(std::abs(expected-ref[idx]),std::abs(expected-out[idx]));
        cpu_max=std::max(cpu_max,e);
        if(!std::isfinite(ref[idx]) || !std::isfinite(out[idx]) || e>1e-5+2e-6*scale) ok=false;
    }
    CUDA(cudaFree(da)); CUDA(cudaFree(db)); CUDA(cudaFree(dc));
    if(!ok || naive<=0 || tiled<=0) { fprintf(stderr,"Validation or timing failed\n"); return 1; }
    double flops=2.0*n*n*n;
    fprintf(stderr,"Validation passed: %zu CPU checks, max GPU difference %.3g, max CPU difference %.3g\n",samples,maxerr,cpu_max);
    printf("%d,%d,%.6f,%.6f,%.3f,%.3f,%.4f,%.6g\n",n,tile,naive,tiled,flops/(naive*1e6),flops/(tiled*1e6),naive/tiled,rel);
    return 0;
}
