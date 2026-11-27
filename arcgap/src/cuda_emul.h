/* cuda_emul.h -- runs arcgap_gpu.cu's kernels on the CPU for tests (build with -DEMUL as C++).
 * One thread per block, blocks one after another: every kernel loops with stride blockDim.x,
 * so with blockDim.x = 1 a block does all of its threads' work in order and __syncthreads()
 * has nothing to wait for. Device memory is host memory. Not for speed. */
#ifndef CUDA_EMUL_H
#define CUDA_EMUL_H
#include <cstdlib>
#include <cstring>
#include <chrono>

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __syncthreads() ((void)0)

struct emul_dim { unsigned x, y, z; };
static emul_dim threadIdx = {0, 0, 0}, blockIdx = {0, 0, 0}, blockDim = {1, 1, 1}, gridDim = {1, 1, 1};

static inline unsigned atomicOr(unsigned *a, unsigned v) { unsigned o = *a; *a |= v; return o; }
static inline unsigned atomicAdd(unsigned *a, unsigned v) { unsigned o = *a; *a += v; return o; }
static inline unsigned long long atomicAdd(unsigned long long *a, unsigned long long v) {
    unsigned long long o = *a; *a += v; return o; }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __ffs(unsigned x) { return __builtin_ffs(x); }

typedef int cudaError_t;
#define cudaSuccess 0
#define cudaMemcpyHostToDevice 1
#define cudaMemcpyDeviceToHost 2
#define cudaLimitStackSize 0
typedef struct { std::chrono::steady_clock::time_point t; } *cudaEvent_t;
static inline cudaError_t cudaMalloc(void **p, size_t n) { *p = malloc(n ? n : 1); return *p ? 0 : 2; }
template <class T> static inline cudaError_t cudaMalloc(T **p, size_t n) { return cudaMalloc((void **)p, n); }
static inline cudaError_t cudaFree(void *p) { free(p); return 0; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
static inline cudaError_t cudaMemset(void *d, int v, size_t n) { memset(d, v, n); return 0; }
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
static inline cudaError_t cudaGetLastError() { return 0; }
static inline const char *cudaGetErrorString(cudaError_t) { return "emulated"; }
static inline cudaError_t cudaDeviceSetLimit(int, size_t) { return 0; }
static inline cudaError_t cudaMemGetInfo(size_t *f, size_t *t) { *f = *t = (size_t)8 << 30; return 0; }
static inline cudaError_t cudaEventCreate(cudaEvent_t *e) { *e = (cudaEvent_t)malloc(sizeof(**e)); return 0; }
static inline cudaError_t cudaEventRecord(cudaEvent_t e, int = 0) { e->t = std::chrono::steady_clock::now(); return 0; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
static inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return 0; }
struct cudaDeviceProp { char name[256]; int multiProcessorCount; size_t totalGlobalMem; int major, minor; };
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int) {
    strcpy(p->name, "CPU emulation"); p->multiProcessorCount = 1; p->totalGlobalMem = (size_t)8 << 30;
    p->major = 0; p->minor = 0; return 0; }

typedef int cudaStream_t;
static inline cudaError_t cudaStreamCreate(cudaStream_t *s) { *s = 0; return 0; }
static inline cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) { *lo = 0; *hi = 0; return 0; }
#define cudaStreamNonBlocking 1
static inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, unsigned, int) { *s = 0; return 0; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
static inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return 0; }
static inline cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, int, cudaStream_t) { memcpy(d, s, n); return 0; }
static inline cudaError_t cudaMemsetAsync(void *d, int v, size_t n, cudaStream_t) { memset(d, v, n); return 0; }
#define LAUNCH_S(kernel, grid, block, shmem, stream, ...) LAUNCH(kernel, grid, block, shmem, __VA_ARGS__)

#define LAUNCH(kernel, grid, block, shmem, ...)                                       \
    do {                                                                              \
        gridDim.x = (unsigned)(grid); blockDim.x = 1;                                 \
        for (blockIdx.x = 0; blockIdx.x < gridDim.x; blockIdx.x++) kernel(__VA_ARGS__); \
    } while (0)
#endif
