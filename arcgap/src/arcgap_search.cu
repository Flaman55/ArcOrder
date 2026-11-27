/* arcgap_search.cu -- ArcGap search: prime gaps >= G on the GPU by the jump walk, with an
 * optional proof that the list is complete.
 *
 *   --mode search      (default) the small-prime sieve of each run, then the jump walk: from a
 *                      prime p, the last sieve survivor at or below p + G - 1 is tested, walking
 *                      down to p; a prime met there is the new p (an anchor), none means a gap
 *                      >= G, closed by walking up to the next prime. Base-2 Fermat tests only
 *                      where the walk needs them. The walk runs in waves: every slice of the run
 *                      is a walker (a small state machine), each launch gives every live walker
 *                      up to --wave-steps tests and packs the walkers still alive into a dense
 *                      list, so the lanes of a warp run the expensive test together. The sieve
 *                      of the next run goes on a second bitmap in a low-priority stream while
 *                      the current run is walked. Every gap found gets 13-base Miller-Rabin on
 *                      both ends on the CPU: below 3.317e24 each gap listed is proved (its inner
 *                      numbers are composite by a sieve factor or a failed Fermat test).
 *   --certify          also proves the list complete: every anchor is stored, and after each run
 *                      a dense kernel gives it a strong Miller-Rabin test with the first 11, 12
 *                      or 13 prime bases, a proof of primality below 3.317e24; an anchor that
 *                      fails (a base-2 pseudoprime) is marked composite and the run is walked
 *                      again. With every anchor prime, consecutive anchors lie less than G apart,
 *                      so no gap >= G can hide.
 *   --mode test | sieve | sievetest | walk    diagnostics: the test alone, the sieve alone, the
 *                      sieve with every survivor tested, the walk with one thread per slice.
 *
 * The bitmap of a run is the wheel-30 bitmap of arcgap_sieve.cu (byte b, bit j: first + 30 b +
 * res_of(j); set = has a factor <= --sieve-max), sieved by the same kernels. Every walker owns
 * a slice of the run and the gaps whose lower prime lies in it; its walks may read on into the
 * next slices and into the run's margin.
 *
 * Numbers below 2^95 (the Montgomery arithmetic of the test needs n < R/2, R = 2^96).
 * License: Apache-2.0
 */
#ifdef EMUL
#include "cuda_emul.h"
#else
#include <cuda_runtime.h>
#define LAUNCH(kernel, grid, block, shmem, ...) kernel<<<(grid), (block), (shmem)>>>(__VA_ARGS__)
#define LAUNCH_S(kernel, grid, block, shmem, stream, ...) \
    kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)
#endif
#include <chrono>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <string>
#include <vector>
#include <algorithm>
#include "gear_gpu.cuh"

typedef unsigned __int128 u128;
typedef uint64_t u64;
typedef uint32_t u32;

#define SEG_BYTES 32768u
#define SEG_WORDS (SEG_BYTES / 4)
#define NONE64 UINT64_MAX

/* ---------------------------------------------- wheel 30 and the small sieve (arcgap_sieve.cu) */
__host__ __device__ static inline u32 res_of(u32 j) {   /* 1 7 11 13 17 19 23 29 */
    return (u32)((0x1D1713110D0B0701ull >> (8 * j)) & 0xFF);
}
__host__ __device__ static inline int bit_of(u32 r) {   /* j with res_of(j) = r, -1 if none */
    const u32 mask = (1u << 1) | (1u << 7) | (1u << 11) | (1u << 13) | (1u << 17) | (1u << 19) |
                     (1u << 23) | (1u << 29);
    if (!((mask >> r) & 1)) return -1;
#ifdef __CUDA_ARCH__
    return __popc(mask & ((1u << r) - 1));
#else
    return __builtin_popcount(mask & ((1u << r) - 1));
#endif
}


/* ------------------------------------------------------------------ phase (v7.4) --------- */
/* first mod p as engine v7.4's phase_rem(): for p in [dbl_min_p, 2^53) the quotient comes from
 * one double division (below 2^50 its error is under one unit) and the remainder is corrected
 * exactly in 64 bits; other p take the 128-bit remainder. */
#define DBL_QUOT_BITS 50
#define DBL_EXACT_LIMIT (1ull << 53)
struct Phase {
    u64 hi, lo, dbl_min_p, dbl_width;
    double fd;
};
static Phase phase_make(u128 first) {
    Phase c;
    c.hi = (u64)(first >> 64);
    c.lo = (u64)first;
    c.fd = (double)first;
    const u128 min_p = (first >> DBL_QUOT_BITS) + 1;
    c.dbl_min_p = min_p >= DBL_EXACT_LIMIT ? DBL_EXACT_LIMIT : (u64)min_p;
    c.dbl_width = DBL_EXACT_LIMIT - c.dbl_min_p;
    return c;
}
__host__ __device__ static inline u64 phase_rem(const Phase &c, u64 p) {
#ifdef __CUDA_ARCH__
    /* On the GPU neither path of v7.4 is cheap: below dbl_min_p (8.9e10 at 1e26) v7.4 relies on
     * the CPU's 128/64 divide instruction, which a GPU emulates in software, and above it on a
     * double division, at 1/64 rate on a GeForce. One reciprocal of p (divq.cuh) gives the
     * same exact remainder with multiplications only. */
    uint64_t r;
    divq_div(divq_make(p), ((u128)c.hi << 64) | c.lo, &r);
    return r;
#endif
    if (p - c.dbl_min_p < c.dbl_width) {
        const u64 q = (u64)(c.fd / (double)p);
        int64_t r = (int64_t)(c.lo - q * p);
        if (r < 0) r += (int64_t)p;
        else if ((u64)r >= p) r -= (int64_t)p;
        return (u64)r;
    }
    return (u64)((((u128)c.hi << 64) | c.lo) % p);
}
/* inverse of r mod 30 for r coprime to 30 (v7.4's INV30) */
__host__ __device__ static inline u32 inv30(u32 r) {
    switch (r) { case 1: return 1; case 7: return 13; case 11: return 11; case 13: return 7;
                 case 17: return 23; case 19: return 19; case 23: return 17; default: return 29; }
}
/* For prime p and first = 0 mod 30: calls emit(j, byte) for the first multiple of p in each of
 * the 8 wheel classes at or above first (v7.4 first_wheel_multiple(), all eight classes):
 * x = (p - first mod p) mod p gives first + x = p k0 with k0 = x p^-1 (mod 30); the multiples
 * p k with k coprime to 30 follow at x + t p, t < 30. */
template <class Emit>
__host__ __device__ static inline void wheel_starts(u64 rem, u64 p, Emit &emit) {
    const u64 x = rem ? p - rem : 0;
    const u32 pm = (u32)(p % 30), k0 = (u32)((x % 30) * inv30(pm) % 30);
    for (u32 jk = 0; jk < 8; jk++) {                /* the 8 k coprime to 30 */
        const u32 k = res_of(jk), t = (k + 30 - k0) % 30;
        const u64 o = x + (u64)t * p;               /* first + o = p k */
        emit((u32)bit_of((k * pm) % 30), o / 30);
    }
}

__device__ static inline void mark_bit(u32 *bm, u64 b, u32 j) {
    atomicOr(&bm[b >> 2], 1u << (((u32)(b & 3) << 3) + j));
}

/* ---------------------------------------------------------------- kernels ----------------- */

/* st[8 i + j]: byte of the first multiple of pr[i] in class j at or above first (first % 30 = 0;
 * the byte may lie beyond the buffer). */
struct StartStore {
    u64 *st;
    __host__ __device__ void operator()(u32 j, u64 x) { st[j] = x; }
};
__global__ void k_starts(const u32 *pr, u32 n, Phase ph, u64 *st) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const u64 p = pr[i];
        StartStore e = {st + (u64)i * 8};
        wheel_starts(phase_rem(ph, p), p, e);
    }
}

/* The multiples of pr[0..n) in a bitmap of n_bytes bytes, segment by segment in shared memory.
 * Writes every word of the bitmap (so it needs no clearing first). */
__global__ void k_small(u32 *bm, u64 n_bytes, const u32 *pr, const u64 *st, u32 n) {
    __shared__ u32 sm[SEG_WORDS];
    const u64 n_seg = (n_bytes + SEG_BYTES - 1) / SEG_BYTES;
    for (u64 seg = blockIdx.x; seg < n_seg; seg += gridDim.x) {
        const u64 sb = seg * SEG_BYTES;
        const u64 len = n_bytes - sb < SEG_BYTES ? n_bytes - sb : SEG_BYTES;
        for (u32 w = threadIdx.x; w < SEG_WORDS; w += blockDim.x) sm[w] = 0;
        __syncthreads();
        for (u32 k = threadIdx.x; k < n * 8; k += blockDim.x) {
            const u64 p = pr[k >> 3], s = st[k];
            const u32 j = k & 7;
            u64 off = s >= sb ? s - sb : (p - (sb - s) % p) % p;
            for (; off < len; off += p) atomicOr(&sm[off >> 2], 1u << (((u32)(off & 3) << 3) + j));
        }
        __syncthreads();
        const u64 w0 = sb >> 2, nw = (len + 3) >> 2;
        for (u32 w = threadIdx.x; w < nw; w += blockDim.x) bm[w0 + w] = sm[w];
        __syncthreads();
    }
}


/* ---------------------------------------------- 96-bit Montgomery and the Fermat test (prp_bench.cu) */
struct N3d { u32 w[3]; };
struct N3 { u32 w[3]; };

__host__ __device__ static inline bool ge3(const u32 a[3], const u32 b[3]) {
    if (a[2] != b[2]) return a[2] > b[2];
    if (a[1] != b[1]) return a[1] > b[1];
    return a[0] >= b[0];
}
__host__ __device__ static inline void sub3(u32 a[3], const u32 b[3]) {
    u64 t = (u64)a[0] - b[0];
    a[0] = (u32)t;
    t = (u64)a[1] - b[1] - ((t >> 32) & 1);
    a[1] = (u32)t;
    a[2] = a[2] - b[2] - (u32)((t >> 32) & 1);
}
/* x = 2x mod n, x < n < 2^95 */
__host__ __device__ static inline void dbl3(u32 x[3], const u32 n[3]) {
    x[2] = (x[2] << 1) | (x[1] >> 31);
    x[1] = (x[1] << 1) | (x[0] >> 31);
    x[0] <<= 1;
    if (ge3(x, n)) sub3(x, n);
}
/* x = 2x mod n if bit, else x unchanged; no branch (x < n < 2^95) */
__host__ __device__ static inline void dbl3_if(u32 x[3], const u32 n[3], u32 bit) {
    const u32 t0 = x[0] << 1, t1 = (x[1] << 1) | (x[0] >> 31), t2 = (x[2] << 1) | (x[1] >> 31);
    u64 d = (u64)t0 - n[0];
    const u32 s0 = (u32)d;
    d = (u64)t1 - n[1] - ((d >> 32) & 1);
    const u32 s1 = (u32)d;
    d = (u64)t2 - n[2] - ((d >> 32) & 1);
    const u32 s2 = (u32)d;
    const u32 ge = 1u - (u32)((d >> 32) & 1);          /* 2x >= n */
    const u32 m_s = 0u - (bit & ge), m_t = 0u - (bit & (ge ^ 1u)), m_x = 0u - (bit ^ 1u);
    x[0] = (s0 & m_s) | (t0 & m_t) | (x[0] & m_x);
    x[1] = (s1 & m_s) | (t1 & m_t) | (x[1] & m_x);
    x[2] = (s2 & m_s) | (t2 & m_t) | (x[2] & m_x);
}
/* r = a b R^-1 mod n (CIOS), a, b < n < 2^95, ninv = -n^-1 mod 2^32 */
__host__ __device__ static inline void mul3(u32 r[3], const u32 a[3], const u32 b[3],
                                            const u32 n[3], u32 ninv) {
    u32 t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        u64 c = (u64)a[i] * b[0] + t0;
        t0 = (u32)c;
        c = (c >> 32) + (u64)a[i] * b[1] + t1;
        t1 = (u32)c;
        c = (c >> 32) + (u64)a[i] * b[2] + t2;
        t2 = (u32)c;
        c = (c >> 32) + t3;
        t3 = (u32)c;
        const u32 t4 = (u32)(c >> 32);
        const u32 m = t0 * ninv;
        c = ((u64)m * n[0] + t0) >> 32;
        c += (u64)m * n[1] + t1;
        t0 = (u32)c;
        c = (c >> 32) + (u64)m * n[2] + t2;
        t1 = (u32)c;
        c = (c >> 32) + t3;
        t2 = (u32)c;
        t3 = t4 + (u32)(c >> 32);
    }
    r[0] = t0;
    r[1] = t1;
    r[2] = t2;
    if (t3 || ge3(r, n)) sub3(r, n);
}

/* r = a^2 R^-1 mod n, a < n < 2^95: the square with 6 products (3 squares, 3 doubled cross
 * products) instead of the 9 of mul3, then the Montgomery reduction (SOS); r may be a */
__host__ __device__ static inline void sqr3(u32 r[3], const u32 a[3], const u32 n[3], u32 ninv) {
    const u64 c01 = (u64)a[0] * a[1], c02 = (u64)a[0] * a[2], c12 = (u64)a[1] * a[2];
    u64 p;
    /* X = c01 B + c02 B^2 + c12 B^3 (B = 2^32) as words x1..x4 */
    const u32 x1 = (u32)c01;
    p = (c01 >> 32) + (u32)c02;
    const u32 x2 = (u32)p;
    p = (p >> 32) + (c02 >> 32) + (u32)c12;
    const u32 x3 = (u32)p;
    p = (p >> 32) + (c12 >> 32);
    const u32 x4 = (u32)p;
    /* 2X as words y1..y5 */
    const u32 y1 = x1 << 1, y2 = (x2 << 1) | (x1 >> 31), y3 = (x3 << 1) | (x2 >> 31),
              y4 = (x4 << 1) | (x3 >> 31), y5 = x4 >> 31;
    const u64 s0 = (u64)a[0] * a[0], s1 = (u64)a[1] * a[1], s2 = (u64)a[2] * a[2];
    u32 t[6];
    t[0] = (u32)s0;
    p = (s0 >> 32) + y1;               t[1] = (u32)p;
    p = (p >> 32) + (u32)s1 + y2;      t[2] = (u32)p;
    p = (p >> 32) + (s1 >> 32) + y3;   t[3] = (u32)p;
    p = (p >> 32) + (u32)s2 + y4;      t[4] = (u32)p;
    p = (p >> 32) + (s2 >> 32) + y5;   t[5] = (u32)p;
    /* reduction: T + m N, word by word; T + m N < R 2n < 2^192, so nothing passes t[5] */
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const u32 m = t[i] * ninv;
        p = (u64)m * n[0] + t[i];
        p = (p >> 32) + (u64)m * n[1] + t[i + 1];
        t[i + 1] = (u32)p;
        p = (p >> 32) + (u64)m * n[2] + t[i + 2];
        t[i + 2] = (u32)p;
#pragma unroll
        for (int k = i + 3; k < 6; k++) {
            p = (p >> 32) + t[k];
            t[k] = (u32)p;
        }
    }
    r[0] = t[3];
    r[1] = t[4];
    r[2] = t[5];
    if (ge3(r, n)) sub3(r, n);
}

__host__ __device__ static inline int clz32(u32 x) {
#ifdef __CUDA_ARCH__
    return __clz((int)x);
#else
    return __builtin_clz(x);
#endif
}

/* 2^(n-1) = 1 (mod n) for odd n, 3 < n < 2^95 */
__host__ __device__ static inline bool fermat2(const u32 n[3]) {
    u32 inv = n[0];                                   /* n^-1 mod 2^32 by Newton */
#pragma unroll
    for (int i = 0; i < 4; i++) inv *= 2 - n[0] * inv;
    const u32 ninv = 0u - inv;
    /* e = n - 1, walked from its top bit; n odd, so e has the top bit of n */
    const u32 e[3] = {n[0] - 1, n[1], n[2]};
    int top = e[2] ? 64 + 31 - clz32(e[2]) : (e[1] ? 32 + 31 - clz32(e[1]) : 31 - clz32(e[0]));
#ifdef FERMAT_V1
    u32 one[3] = {1, 0, 0};                           /* R mod n by 96 doublings of 1 */
    for (int i = 0; i < 96; i++) dbl3(one, n);
#else
    /* R mod n: with b = top + 1 the bit length of n, 2^(b-1) <= n < 2^b, so 2^b - n < n is
     * 2^b mod n; 96 - b doublings take it to 2^96 mod n */
    u32 one[3] = {0, 0, 0};
    one[(top + 1) >> 5] = 1u << ((top + 1) & 31);
    sub3(one, n);
    for (int i = top + 1; i < 96; i++) dbl3(one, n);
#endif
    u32 x[3] = {one[0], one[1], one[2]};
    dbl3(x, n);                                       /* the top bit: x = 2 (Montgomery form) */
    for (int b = top - 1; b >= 0; b--) {
#ifdef FERMAT_SQR   /* 6 products instead of 9, yet 3-8% slower on an RTX 5070 (measured) */
        sqr3(x, x, n, ninv);
#else
        mul3(x, x, x, n, ninv);
#endif
#ifdef FERMAT_V1
        if ((e[b >> 5] >> (b & 31)) & 1) dbl3(x, n);
#else
        dbl3_if(x, n, (e[b >> 5] >> (b & 31)) & 1);
#endif
    }
    return x[0] == one[0] && x[1] == one[1] && x[2] == one[2];
}


/* the number first + off as three words */
__host__ __device__ static inline void num3(u64 f_lo, u32 f_hi, u64 off, u32 n[3]) {
    const u64 s = f_lo + off;
    n[0] = (u32)s;
    n[1] = (u32)(s >> 32);
    n[2] = f_hi + (u32)(s < f_lo);
}
__host__ __device__ static inline bool prp_at(u64 f_lo, u32 f_hi, u64 off) {
    u32 n[3];
    num3(f_lo, f_hi, off, n);
    return fermat2(n);
}

/* ---------------------------------------------------------------- bitmap walking ---------- */
__host__ __device__ static inline u32 byte_at(const u32 *bm, u64 b) {
    return (bm[b >> 2] >> ((u32)(b & 3) << 3)) & 0xFF;
}
__host__ __device__ static inline u64 slot_off(u64 s) { return 30 * (s >> 3) + res_of((u32)(s & 7)); }
/* last slot with offset <= v (v >= 1) */
__host__ __device__ static inline u64 slot_le(u64 v) {
    const u64 b = v / 30;
    const u32 r = (u32)(v - 30 * b);
    int j = -1;
    for (int k = 7; k >= 0; k--) if (res_of((u32)k) <= r) { j = k; break; }
    return j < 0 ? (b - 1) * 8 + 7 : b * 8 + (u64)j;
}
/* first slot with offset >= v */
__host__ __device__ static inline u64 slot_ge(u64 v) {
    const u64 b = v / 30;
    const u32 r = (u32)(v - 30 * b);
    for (u32 k = 0; k < 8; k++) if (res_of(k) >= r) return b * 8 + k;
    return (b + 1) * 8;
}
/* next survivor (unset bit) at or after s, NONE64 if none below n_slots */
__host__ __device__ static inline u64 next_cand(const u32 *bm, u64 s, u64 n_slots) {
    while (s < n_slots) {
        const u32 v = byte_at(bm, s >> 3) >> (s & 7);
        if (!(v & 1)) return s;
        if (v == (0xFFu >> (s & 7))) s = (s | 7) + 1; else s++;
    }
    return NONE64;
}
/* last survivor at or before s and above floor_excl, NONE64 if none */
__host__ __device__ static inline u64 prev_cand(const u32 *bm, u64 s, u64 floor_excl) {
    while (s != NONE64 && s > floor_excl) {
        if (!((byte_at(bm, s >> 3) >> (s & 7)) & 1)) return s;
        if ((s & 7) == 7 && byte_at(bm, s >> 3) == 0xFF) s -= 8; else s--;
    }
    return NONE64;
}

/* sievetest: thread c tests every survivor of bytes [c * chunk, ...) inside [lo_off, hi_off) */
__global__ void k_testall(const u32 *bm, u64 n_bytes, u64 chunk, u64 lo_off, u64 hi_off, u64 f_lo,
                          u32 f_hi, unsigned long long *cnt) {
    const u64 n_chunks = (n_bytes + chunk - 1) / chunk;
    for (u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x; c < n_chunks;
         c += (u64)gridDim.x * blockDim.x) {
        unsigned long long tests = 0, pass = 0;
        const u64 b1 = n_bytes - c * chunk < chunk ? n_bytes : (c + 1) * chunk;
        for (u64 b = c * chunk; b < b1; b++) {
            u32 free = ~byte_at(bm, b) & 0xFF;
            while (free) {
                const u32 j = __ffs(free) - 1;
                free &= free - 1;
                const u64 o = 30 * b + res_of(j);
                if (o < lo_off || o >= hi_off) continue;
                tests++;
                pass += prp_at(f_lo, f_hi, o);
            }
        }
        atomicAdd(&cnt[0], tests);
        atomicAdd(&cnt[1], pass);
    }
}

/* walk: thread t owns slots [own_lo + t * slice, ...) below own_hi; gaps >= G recorded as
 * (offset of p, gap); cnt[0] tests, cnt[1] gaps, cnt[2] walks that ran off the buffer */
__global__ void k_walk(const u32 *bm, u64 n_slots, u64 own_lo, u64 own_hi, u64 slice, u64 end_off,
                       u64 G, u64 f_lo, u32 f_hi, u64 *g_pos, u64 *g_gap, unsigned cap,
                       unsigned long long *cnt) {
    const u64 n_slices = (own_hi - own_lo + slice - 1) / slice;
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n_slices;
         t += (u64)gridDim.x * blockDim.x) {
        const u64 lo = own_lo + t * slice;
        const u64 hi = own_hi - lo < slice ? own_hi : lo + slice;
        unsigned long long tests = 0;
        u64 p = next_cand(bm, lo, n_slots);
        while (p != NONE64 && p < hi) {
            tests++;
            if (prp_at(f_lo, f_hi, slot_off(p))) break;
            p = next_cand(bm, p + 1, n_slots);
        }
        u64 known = p;
        bool bad = false;
        while (p != NONE64 && p < hi) {
            const u64 vp = slot_off(p);
            const u64 s = slot_le(vp + G - 1);
            if (s >= n_slots) { bad = true; break; }
            const u64 floor_excl = known > p ? known : p;
            u64 c = prev_cand(bm, s, floor_excl);
            bool found = false;
            while (c != NONE64) {
                tests++;
                if (prp_at(f_lo, f_hi, slot_off(c))) { found = true; break; }
                c = prev_cand(bm, c - 1, floor_excl);
            }
            if (found) { p = c; known = s; continue; }
            u64 q = next_cand(bm, s + 1, n_slots);
            bool closed = false;
            while (q != NONE64) {
                const u64 vq = slot_off(q);
                if (vq >= end_off) break;
                tests++;
                if (prp_at(f_lo, f_hi, vq)) { closed = true; break; }
                q = next_cand(bm, q + 1, n_slots);
            }
            if (!closed) { if (q == NONE64) bad = true; break; }
            const unsigned i = atomicAdd((unsigned *)&cnt[3], 1u);
            if (i < cap) { g_pos[i] = vp; g_gap[i] = slot_off(q) - vp; }
            p = q;
            known = q;
        }
        atomicAdd(&cnt[0], tests);
        if (bad) atomicAdd(&cnt[2], 1ull);
    }
}

/* ------------------------------------------------------- strong Miller-Rabin (certify) ---- */
/* x = x + y mod n, x, y < n < 2^95 */
__host__ __device__ static inline void add3mod(u32 x[3], const u32 y[3], const u32 n[3]) {
    u64 t = (u64)x[0] + y[0];
    x[0] = (u32)t;
    t = (t >> 32) + x[1] + y[1];
    x[1] = (u32)t;
    x[2] = x[2] + y[2] + (u32)(t >> 32);
    if (ge3(x, n)) sub3(x, n);
}
__host__ __device__ static inline bool eq3(const u32 a[3], const u32 b[3]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}
/* strong probable prime to the first nb prime bases (nb <= 13), odd n with 41 < n < 2^95:
 * a proof of primality for n < 3825123056546413051 (nb 11), < 318665857834031151167461 (nb 12),
 * < 3317044064679887385961981 (nb 13) */
__host__ __device__ static inline bool mr_bases(const u32 n[3], int nb) {
    const u32 B[13] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    u32 inv = n[0];
#pragma unroll
    for (int i = 0; i < 4; i++) inv *= 2 - n[0] * inv;
    const u32 ninv = 0u - inv;
    const u128 nn = ((u128)n[2] << 64) | ((u128)n[1] << 32) | n[0];
    u128 d = nn - 1;
    int s = 0;
    while (!(d & 1)) { d >>= 1; s++; }
    const u32 em[3] = {n[0] - 1, n[1], n[2]};
    const int topn = em[2] ? 64 + 31 - clz32(em[2]) : (em[1] ? 32 + 31 - clz32(em[1]) : 31 - clz32(em[0]));
    u32 one[3] = {0, 0, 0};                           /* R mod n, as in fermat2 */
    one[(topn + 1) >> 5] = 1u << ((topn + 1) & 31);
    sub3(one, n);
    for (int i = topn + 1; i < 96; i++) dbl3(one, n);
    u32 m1[3] = {n[0], n[1], n[2]};                   /* n - 1 in Montgomery form: n - R */
    sub3(m1, one);
    int topd = 0;
    for (u128 t = d; t > 1; t >>= 1) topd++;
    for (int k = 0; k < nb; k++) {
        u32 am[3] = {0, 0, 0};                        /* a R mod n by double-and-add */
        for (int bb = 5; bb >= 0; bb--) {
            dbl3_if(am, n, 1u);
            if ((B[k] >> bb) & 1) add3mod(am, one, n);
        }
        u32 x[3] = {am[0], am[1], am[2]};
        for (int bb = topd - 1; bb >= 0; bb--) {
            mul3(x, x, x, n, ninv);
            if ((u32)(d >> bb) & 1) mul3(x, x, am, n, ninv);
        }
        if (eq3(x, one) || eq3(x, m1)) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) {
            mul3(x, x, x, n, ninv);
            if (eq3(x, m1)) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}
/* certify: anchors anc[0..n) (offsets from first); failures to bad_off, count in cnt[6] */
__global__ void k_certify(const u64 *anc, unsigned n, u64 f_lo, u32 f_hi, int nb, u64 *bad_off,
                          unsigned bad_cap, unsigned long long *cnt) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u32 w[3];
        num3(f_lo, f_hi, anc[i], w);
        if (!mr_bases(w, nb)) {
            const unsigned k = atomicAdd((unsigned *)&cnt[6], 1u);
            if (k < bad_cap) bad_off[k] = anc[i];
        }
    }
}

/* ------------------------------------------------------------------ walk in waves -------- */
/* A walker owns slots [lo, hi) like a thread of k_walk; its state names the next number to test
 * (cur) and what a result means there:
 *   W_UP    looking for the first prime at or after lo
 *   W_DOWN  from prime p, walking down from s = last slot <= p + G - 1 towards max(known, p)
 *   W_CLOSE no prime in (p, p + G): walking up from s to the prime that closes a gap >= G */
enum { W_UP = 0, W_DOWN = 1, W_CLOSE = 2, W_DONE = 3 };
struct Walker { u64 cur, p, known, s, hi; u32 phase, pad; };
struct WalkCtx {
    const u32 *bm;
    u64 n_slots, end_off, G, f_lo;
    u32 f_hi;
    unsigned cap;
    u64 *g_pos, *g_gap;
    unsigned long long *cnt;
    u64 *anc;              /* --certify: accepted primes (offsets), count in cnt[4] */
    unsigned anc_cap;
};
__device__ static inline void w_anchor(u64 slot, const WalkCtx &x) {
    if (!x.anc) return;
    const unsigned i = atomicAdd((unsigned *)&x.cnt[4], 1u);
    if (i < x.anc_cap) x.anc[i] = slot_off(slot);
}

/* from a new prime p: set up the next down walk (or the close-up walk, or finish) */
__device__ static inline void w_jump(Walker &w, const WalkCtx &x) {
    if (w.p >= w.hi) { w.phase = W_DONE; return; }
    w.s = slot_le(slot_off(w.p) + x.G - 1);
    if (w.s >= x.n_slots) { w.phase = W_DONE; atomicAdd(&x.cnt[2], 1ull); return; }
    w.cur = prev_cand(x.bm, w.s, w.known > w.p ? w.known : w.p);
    if (w.cur != NONE64) { w.phase = W_DOWN; return; }
    w.cur = next_cand(x.bm, w.s + 1, x.n_slots);
    w.phase = W_CLOSE;
}
/* make sure cur is a number to test, or finish */
__device__ static inline void w_settle(Walker &w, const WalkCtx &x) {
    if (w.phase == W_UP) {
        if (w.cur == NONE64 || w.cur >= w.hi) w.phase = W_DONE;
    } else if (w.phase == W_CLOSE) {
        if (w.cur == NONE64) { w.phase = W_DONE; atomicAdd(&x.cnt[2], 1ull); }
        else if (slot_off(w.cur) >= x.end_off) w.phase = W_DONE;
    }
}
/* apply the result of the test of cur */
__device__ static inline void w_step(Walker &w, bool prime, const WalkCtx &x) {
    if (w.phase == W_UP) {
        if (prime) { w_anchor(w.cur, x); w.p = w.known = w.cur; w_jump(w, x); }
        else w.cur = next_cand(x.bm, w.cur + 1, x.n_slots);
    } else if (w.phase == W_DOWN) {
        if (prime) { w_anchor(w.cur, x); w.p = w.cur; w.known = w.s; w_jump(w, x); }
        else {
            w.cur = prev_cand(x.bm, w.cur - 1, w.known > w.p ? w.known : w.p);
            if (w.cur == NONE64) { w.cur = next_cand(x.bm, w.s + 1, x.n_slots); w.phase = W_CLOSE; }
        }
    } else {                                           /* W_CLOSE */
        if (prime) {
            const u64 vp = slot_off(w.p);
            const unsigned i = atomicAdd((unsigned *)&x.cnt[3], 1u);
            if (i < x.cap) { x.g_pos[i] = vp; x.g_gap[i] = slot_off(w.cur) - vp; }
            w_anchor(w.cur, x);
            w.p = w.known = w.cur;
            w_jump(w, x);
        } else w.cur = next_cand(x.bm, w.cur + 1, x.n_slots);
    }
    if (w.phase != W_DONE) w_settle(w, x);
}

__global__ void k_wave_init(u64 own_lo, u64 own_hi, u64 slice, u64 n_slices, WalkCtx x, Walker *out,
                            unsigned *n_out) {
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n_slices;
         t += (u64)gridDim.x * blockDim.x) {
        Walker w;
        const u64 lo = own_lo + t * slice;
        w.hi = own_hi - lo < slice ? own_hi : lo + slice;
        w.p = w.known = w.s = 0;
        w.pad = 0;
        w.cur = next_cand(x.bm, lo, x.n_slots);
        w.phase = W_UP;
        w_settle(w, x);
        if (w.phase != W_DONE) out[atomicAdd(n_out, 1u)] = w;
    }
}

__global__ void k_wave(const Walker *in, unsigned n_in, u32 steps, WalkCtx x, Walker *out,
                       unsigned *n_out) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n_in;
         i += (u64)gridDim.x * blockDim.x) {
        Walker w = in[i];
        unsigned long long tests = 0;
        for (u32 k = 0; k < steps && w.phase != W_DONE; k++) {
            tests++;
            w_step(w, prp_at(x.f_lo, x.f_hi, slot_off(w.cur)), x);
        }
        if (w.phase != W_DONE) out[atomicAdd(n_out, 1u)] = w;
        atomicAdd(&x.cnt[0], tests);
    }
}

/* test mode: thread t tests odd numbers base + 2 (t per + j) */
__global__ void k_testonly(u64 f_lo, u32 f_hi, u32 per, u64 n_threads, unsigned long long *cnt) {
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n_threads;
         t += (u64)gridDim.x * blockDim.x) {
        unsigned c = 0;
        for (u32 j = 0; j < per; j++) c += prp_at(f_lo, f_hi, 2 * (t * per + j));
        atomicAdd(&cnt[1], (unsigned long long)c);
    }
}

/* ---------------------------------------------------------- host reference ---------------- */
static u128 mulmod128(u128 a, u128 b, u128 m) {          /* a, b < m < 2^96 */
    u128 r = 0;
    a %= m;
    while (b) {
        if (b & 1) { r += a; if (r >= m) r -= m; }
        a <<= 1; if (a >= m) a -= m;
        b >>= 1;
    }
    return r;
}
static bool fermat2_ref(u128 n) {
    u128 r = 1, b = 2, e = n - 1;
    while (e) {
        if (e & 1) r = mulmod128(r, b, n);
        b = mulmod128(b, b, n);
        e >>= 1;
    }
    return r == 1;
}

/* 13-base Miller-Rabin on the CPU (deterministic below 3.317e24) */
static bool mr13(u128 n) {
    static const unsigned B[13] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    for (unsigned b : B) if (n % b == 0) return n == b;
    u128 d = n - 1;
    int s = 0;
    while (!(d & 1)) { d >>= 1; s++; }
    for (unsigned b : B) {
        u128 x = 1, a = b, e = d;
        while (e) { if (e & 1) x = mulmod128(x, a, n); a = mulmod128(a, a, n); e >>= 1; }
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) { x = mulmod128(x, x, n); if (x == n - 1) { ok = true; break; } }
        if (!ok) return false;
    }
    return true;
}
static u128 parse(const char *s) {
    std::string t(s);
    size_t c = t.find('^');
    if (c != std::string::npos) return (u128)1 << atoi(t.c_str() + c + 1);
    size_t e = t.find_first_of("eE");
    if (e != std::string::npos) {
        std::string m = t.substr(0, e);
        int ex = atoi(t.c_str() + e + 1);
        size_t dot = m.find('.');
        u128 v = 0;
        int frac = 0;
        for (size_t i = 0; i < m.size(); i++) {
            if (m[i] == '.') continue;
            v = v * 10 + (m[i] - '0');
            if (dot != std::string::npos && i > dot) frac++;
        }
        for (int i = 0; i < ex - frac; i++) v *= 10;
        return v;
    }
    u128 v = 0;
    for (char ch : t) v = v * 10 + (ch - '0');
    return v;
}
static std::string str128(u128 x) {
    char b[48]; int i = 47; b[i] = 0;
    if (!x) return "0";
    while (x) { b[--i] = '0' + (int)(x % 10); x /= 10; }
    return b + i;
}
static std::vector<u32> primes_7_to(u64 lim) {
    std::vector<char> s(lim + 1, 1);
    std::vector<u32> out;
    for (u64 i = 2; i * i <= lim; i++) if (s[i]) for (u64 k = i * i; k <= lim; k += i) s[k] = 0;
    for (u64 i = 7; i <= lim; i++) if (s[i]) out.push_back((u32)i);
    return out;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

int main(int argc, char **argv) {
    std::string mode = "walk2", out = "";
    bool g_auto = false;
    double merit = 20.5;
    u128 start = 0, length = 0, span_arg = 0;
    u64 G = 1000, sieve_max = 80000, slice_bytes = 0;
    u32 wave_steps = 16;
    bool overlap = true, certify = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto v = [&]() { return argv[++i]; };
        if (a == "--mode") mode = v();
        else if (a == "--start") start = parse(v());
        else if (a == "--length") length = parse(v());
        else if (a == "--min-gap") {
            const std::string g = v();
            if (g == "auto") g_auto = true; else G = strtoull(g.c_str(), 0, 10);
        }
        else if (a == "--merit") merit = atof(v());
        else if (a == "--sieve-max") sieve_max = (u64)parse(v());
        else if (a == "--span") span_arg = parse(v());
        else if (a == "--slice") slice_bytes = strtoull(v(), 0, 10);
        else if (a == "--out") out = v();
        else if (a == "--no-overlap") overlap = false;
        else if (a == "--certify") certify = true;
        else if (a == "--wave-steps") wave_steps = (u32)strtoul(v(), 0, 10);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (mode == "search") mode = "walk2";
    if (!slice_bytes) slice_bytes = mode == "walk2" ? 1024 : 4096;
    if (certify && (mode != "walk2" || !overlap)) {
        fprintf(stderr, "--certify needs --mode search without --no-overlap\n");
        return 1;
    }
    if (mode == "selftest") { start = (u128)1 << 70; length = 1; }
    if (!start || !length) {
        fprintf(stderr,
                "usage: arcgap_search --start N --length L [--min-gap G | --min-gap auto [--merit M]]\n"
                "       [--certify] [--out FILE] [--sieve-max B] [--span S] [--slice BYTES]\n"
                "       [--wave-steps K] [--no-overlap] [--mode search|selftest|test|sieve|sievetest|walk]\n"
                "  --min-gap auto: the smallest even G >= M ln(start), M = 20.5 by default\n"
                "  (Prime Gap Scout's merit-20.5 policy). Numbers below 2^95.\n");
        return 1;
    }
    if (g_auto) {
        G = (u64)ceill(merit * logl((long double)start));
        G += G & 1;
    }
    const u128 end = start + length;
    if (mode != "selftest" && mode != "test")
        printf("arcgap_search: [%s, %s), gaps >= %llu%s%s\n", str128(start).c_str(), str128(end).c_str(),
               (unsigned long long)G, g_auto ? " (auto)" : "", certify ? ", certify" : "");
    if (end + 4 * (u128)G + 1000000 >= ((u128)1 << 95)) { fprintf(stderr, "numbers must stay below 2^95\n"); return 1; }
    if ((u128)sieve_max * sieve_max >= start) { fprintf(stderr, "--sieve-max too large for this start\n"); return 1; }
#ifdef EMUL
    const u32 TB = 1, GRID = 16;
#else
    const u32 TB = 256;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const u32 GRID = (u32)prop.multiProcessorCount * 32;
#endif
    unsigned long long *d_cnt;
    CK(cudaMalloc(&d_cnt, 8 * 8));
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));

    if (mode == "selftest") {                          /* fermat2 against the 128-bit reference */
        u64 z = 0x9E3779B97F4A7C15ull, n_bad = 0, n_pass = 0, n_tot = 0;
        auto rnd = [&]() { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
        for (int bits = 20; bits <= 95; bits++) {
            for (int k = 0; k < 4000; k++) {
                u128 n = (((u128)rnd() << 64) | rnd()) & ((((u128)1) << bits) - 1);
                n |= (u128)1 << (bits - 1);
                n |= 1;
                if (k & 1) {                           /* make it prime often: walk up to a Fermat prime */
                    while (!fermat2_ref(n)) n += 2;
                    if (n >> bits) continue;
                }
                const u32 w[3] = {(u32)n, (u32)(n >> 32), (u32)(n >> 64)};
                const bool a = fermat2(w), b = fermat2_ref(n);
                n_tot++; n_pass += b; n_bad += a != b;
            }
        }
        /* base-2 pseudoprimes must pass as well */
        const u64 psp[] = {341, 561, 645, 1105, 1387, 1729, 1905, 2047, 2465, 2701, 2821, 3277,
                           4033, 4369, 4371, 4681, 5461, 6601, 7957, 8321, 3825123056546413051ull};
        for (u64 q : psp) {
            const u32 w[3] = {(u32)q, (u32)(q >> 32), 0};
            n_tot++; n_bad += !fermat2(w);
        }
        printf("selftest fermat2: %llu numbers (%llu pass), %llu mismatches\n",
               (unsigned long long)n_tot, (unsigned long long)n_pass, (unsigned long long)n_bad);
        /* mr_bases against the host's 13-base MR; strong pseudoprimes at the edges of 11 and 12 */
        u64 m_bad = 0, m_tot = 0, m_pass = 0;
        for (int bits = 7; bits <= 95; bits++) {
            for (int k = 0; k < 1500; k++) {
                u128 n = (((u128)rnd() << 64) | rnd()) & ((((u128)1) << bits) - 1);
                n |= (u128)1 << (bits - 1);
                n |= 1;
                if (n <= 41) continue;
                if (k % 3 == 0) { while (!fermat2_ref(n)) n += 2; if (n >> bits) continue; }
                const u32 w[3] = {(u32)n, (u32)(n >> 32), (u32)(n >> 64)};
                const bool a = mr_bases(w, 13), b = mr13(n);
                m_tot++; m_pass += b; m_bad += a != b;
            }
        }
        const u128 psi11 = (u128)3825123056546413051ull;              /* strong pseudoprime to 2..31 */
        const u128 psi12 = ((u128)17274ull << 64) | 0xE92817F9FC85B7E5ull;  /* 318665857834031151167461 */
        auto W = [](u128 v, u32 o[3]) { o[0] = (u32)v; o[1] = (u32)(v >> 32); o[2] = (u32)(v >> 64); };
        u32 w11[3], w12[3];
        W(psi11, w11); W(psi12, w12);
        const bool e1 = mr_bases(w11, 11) && !mr_bases(w11, 12);
        const bool e2 = mr_bases(w12, 12) && !mr_bases(w12, 13);
        printf("selftest mr_bases: %llu numbers (%llu prime), %llu mismatches; psi11 %s, psi12 %s (%s, %s)\n",
               (unsigned long long)m_tot, (unsigned long long)m_pass, (unsigned long long)m_bad,
               e1 ? "ok" : "WRONG", e2 ? "ok" : "WRONG", str128(psi11).c_str(), str128(psi12).c_str());
        return (n_bad || m_bad || !e1 || !e2) ? 1 : 0;
    }
    if (mode == "test") {
        const u32 per = 64;
        const u64 tests = (u64)(length / 2);
        const u64 n_threads = (tests + per - 1) / per;
        const u128 b = start | 1;
        CK(cudaMemset(d_cnt, 0, 64));
        CK(cudaEventRecord(e0));
        LAUNCH(k_testonly, (u32)std::min<u64>((n_threads + TB - 1) / TB, 1u << 30), TB, 0, (u64)b,
               (u32)(b >> 64), per, n_threads, d_cnt);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        unsigned long long c[8]; CK(cudaMemcpy(c, d_cnt, 64, cudaMemcpyDeviceToHost));
        printf("mode test       numbers %.3e  time %.3f s  %.3f G numbers/s  %.3e tests/s  pass %llu\n",
               (double)(n_threads * per * 2), ms / 1e3, n_threads * per * 2 / (ms / 1e3) / 1e9,
               n_threads * per / (ms / 1e3), c[1]);
        return 0;
    }

    std::vector<u32> table = primes_7_to(sieve_max);
    const u32 n_pr = (u32)table.size();
    u32 *d_pr; u64 *d_st;
    CK(cudaMalloc(&d_pr, table.size() * 4 + 4));
    CK(cudaMalloc(&d_st, table.size() * 64 + 64));
    CK(cudaMemcpy(d_pr, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    const u64 margin = 4 * G + 200000;                 /* walks may run past the run's end */
    u64 span = span_arg ? (u64)span_arg : (u64)1 << 33;
    span -= span % 30;
    const u64 n_runs = (u64)((length + span - 1) / span);
    const u64 n_bytes_max = (span + margin) / 30 + 4;
    u32 *d_bm;
    CK(cudaMalloc(&d_bm, (n_bytes_max + 3) / 4 * 4));
    const unsigned cap = 1u << 20;
    u64 *d_gp, *d_gg;
    CK(cudaMalloc(&d_gp, (u64)cap * 8)); CK(cudaMalloc(&d_gg, (u64)cap * 8));
    std::vector<u64> gp(cap), gg(cap);
    Walker *d_wa = nullptr, *d_wb = nullptr;
    unsigned *d_nw = nullptr;
    if (mode == "walk2") {
        const u64 max_walkers = n_bytes_max / slice_bytes + 2;
        CK(cudaMalloc(&d_wa, max_walkers * sizeof(Walker)));
        CK(cudaMalloc(&d_wb, max_walkers * sizeof(Walker)));
        CK(cudaMalloc(&d_nw, 8));
    }
    unsigned long long launches = 0;
    /* --certify: anchors are at least G - 2 ln-ish apart; allow one per G/4 numbers */
    u64 *d_anc = nullptr, *d_badoff = nullptr;
    unsigned anc_cap = 0;
    const unsigned bad_cap = 4096;
    int cert_nb = 13;
    bool cert_proof = true;
    unsigned long long anchors = 0, anc_overflow = 0, cert_fail = 0;
    double t_cert_gpu = 0;
    std::vector<u128> cert_bad;
    if (certify) {
        const u128 top = end + 4 * (u128)G + 1000000;
        cert_nb = top < (u128)3825123056546413051ull ? 11
                : top < (((u128)17274ull << 64) | 0xE92817F9FC85B7E5ull) ? 12 : 13;
        cert_proof = top < (((u128)179817ull << 64) | 0x51ADC5B22410A5FDull);
        const u64 per = std::max<u64>(G / 4, 8);
        anc_cap = (unsigned)std::min<u64>((n_bytes_max * 30) / per + 1000000, 0xF0000000ull);
        CK(cudaMalloc(&d_anc, (u64)anc_cap * 8));
        CK(cudaMalloc(&d_badoff, (u64)bad_cap * 8));
    }
    std::vector<std::pair<u128, u64>> gaps;
    double t_sieve = 0, t_work = 0;
    unsigned long long tests = 0, pass = 0, bad = 0;
    double t_wall = 0;
    if (mode == "walk2" && overlap) {
        /* run r is walked on bitmap r & 1 in stream s_wk while run r + 1 is sieved on the other
         * bitmap in stream s_sv; the host has synchronized with walk r - 1 before it queues the
         * sieve of r + 1, so that bitmap is free */
        u32 *bm[2] = {d_bm, nullptr};
        u64 *stv[2] = {d_st, nullptr};
        CK(cudaMalloc(&bm[1], (n_bytes_max + 3) / 4 * 4));
        CK(cudaMalloc(&stv[1], table.size() * 64 + 64));
        int pr_lo, pr_hi;
        CK(cudaDeviceGetStreamPriorityRange(&pr_lo, &pr_hi));
        cudaStream_t s_sv, s_wk;
        CK(cudaStreamCreateWithPriority(&s_sv, cudaStreamNonBlocking, pr_lo));
        CK(cudaStreamCreateWithPriority(&s_wk, cudaStreamNonBlocking, pr_hi));
        cudaEvent_t ev_sv[2];
        CK(cudaEventCreate(&ev_sv[0])); CK(cudaEventCreate(&ev_sv[1]));
        auto run_first = [&](u64 r) { const u128 lo = start + (u128)r * span; return lo - lo % 30; };
        auto run_hi_of = [&](u64 r) { return std::min(end, start + (u128)r * span + span); };
        auto run_bytes = [&](u64 r) {
            const u128 buf_hi = std::min(run_hi_of(r) + margin, end + margin);
            return (u64)((buf_hi - run_first(r) + 29) / 30);
        };
        auto sieve = [&](u64 r) {
            const int b = (int)(r & 1);
            const Phase ph = phase_make(run_first(r));
            LAUNCH_S(k_starts, (n_pr + 255) / 256, TB, 0, s_sv, d_pr, n_pr, ph, stv[b]);
            LAUNCH_S(k_small, GRID, TB, 0, s_sv, bm[b], run_bytes(r), d_pr, stv[b], n_pr);
            CK(cudaEventRecord(ev_sv[b], s_sv));
        };
        CK(cudaDeviceSynchronize());
        const auto w0 = std::chrono::steady_clock::now();
        sieve(0);
        for (u64 r = 0; r < n_runs; r++) {
            const int b = (int)(r & 1);
            const u128 run_lo = start + (u128)r * span, run_hi = run_hi_of(r);
            const u128 first = run_first(r);
            const u128 buf_hi = std::min(run_hi + margin, end + margin);
            const u64 n_bytes = run_bytes(r);
            CK(cudaStreamWaitEvent(s_wk, ev_sv[b], 0));
            if (r + 1 < n_runs) sieve(r + 1);
            const u64 lo_off = (u64)(run_lo - first), hi_off = (u64)(run_hi - first);
            const u64 n_slots = n_bytes * 8;
            const u64 own_lo = slot_ge(lo_off), own_hi = slot_ge(hi_off);
            const u64 slice = slice_bytes * 8;
            const u64 n_slices = (own_hi - own_lo + slice - 1) / slice;
            WalkCtx x;
            x.bm = bm[b]; x.n_slots = n_slots; x.end_off = (u64)(std::min(buf_hi, end) - first);
            x.G = G; x.f_lo = (u64)first; x.f_hi = (u32)(first >> 64); x.cap = cap;
            x.g_pos = d_gp; x.g_gap = d_gg; x.cnt = d_cnt;
            x.anc = d_anc; x.anc_cap = anc_cap;
            unsigned long long c[8];
            for (int pass = 0;; pass++) {
            CK(cudaMemsetAsync(d_cnt, 0, 64, s_wk));
            CK(cudaMemsetAsync(d_nw, 0, 4, s_wk));
            LAUNCH_S(k_wave_init, (u32)((n_slices + TB - 1) / TB), TB, 0, s_wk, own_lo, own_hi, slice,
                     n_slices, x, d_wa, d_nw);
            unsigned n_live;
            CK(cudaMemcpyAsync(&n_live, d_nw, 4, cudaMemcpyDeviceToHost, s_wk));
            CK(cudaStreamSynchronize(s_wk));
            while (n_live) {
                CK(cudaMemsetAsync(d_nw, 0, 4, s_wk));
                LAUNCH_S(k_wave, (u32)((n_live + TB - 1) / TB), TB, 0, s_wk, d_wa, n_live, wave_steps, x,
                         d_wb, d_nw);
                launches++;
                CK(cudaMemcpyAsync(&n_live, d_nw, 4, cudaMemcpyDeviceToHost, s_wk));
                CK(cudaStreamSynchronize(s_wk));
                std::swap(d_wa, d_wb);
            }
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(c, d_cnt, 64, cudaMemcpyDeviceToHost, s_wk));
            CK(cudaStreamSynchronize(s_wk));
            if (certify) {                             /* the run's anchors, all lanes busy */
                const unsigned na = (unsigned)std::min<unsigned long long>(c[4], anc_cap);
                anchors += c[4];
                if (c[4] > anc_cap) anc_overflow += c[4] - anc_cap;
                const auto t0 = std::chrono::steady_clock::now();
                if (na) LAUNCH_S(k_certify, (na + TB - 1) / TB, TB, 0, s_wk, d_anc, na, (u64)first,
                                 (u32)(first >> 64), cert_nb, d_badoff, bad_cap, d_cnt);
                CK(cudaMemcpyAsync(c, d_cnt, 64, cudaMemcpyDeviceToHost, s_wk));
                CK(cudaStreamSynchronize(s_wk));
                CK(cudaGetLastError());
                t_cert_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (c[6]) {
                    /* a pseudoprime was taken for a prime: mark it composite in the bitmap and
                     * walk the run again (the run's gaps are kept only from the clean pass) */
                    std::vector<u64> bo(bad_cap);
                    const unsigned nbad = (unsigned)std::min<unsigned long long>(c[6], bad_cap);
                    CK(cudaMemcpy(bo.data(), d_badoff, nbad * 8ull, cudaMemcpyDeviceToHost));
                    for (unsigned i = 0; i < nbad; i++) {
                        cert_bad.push_back(first + bo[i]);
                        const u64 byte = bo[i] / 30;
                        const int j = bit_of((u32)(bo[i] % 30));
                        u32 word;
                        CK(cudaMemcpy(&word, bm[b] + byte / 4, 4, cudaMemcpyDeviceToHost));
                        word |= 1u << (((u32)(byte & 3) << 3) + (u32)j);
                        CK(cudaMemcpy(bm[b] + byte / 4, &word, 4, cudaMemcpyHostToDevice));
                    }
                    if (c[6] <= bad_cap && pass < 8) { tests += c[0]; continue; }
                    cert_fail += c[6];
                }
            }
            break;
            }
            tests += c[0]; bad += c[2];
            const unsigned ng = (unsigned)std::min<unsigned long long>(c[3], cap);
            if (ng) {
                CK(cudaMemcpyAsync(gp.data(), d_gp, ng * 8ull, cudaMemcpyDeviceToHost, s_wk));
                CK(cudaMemcpyAsync(gg.data(), d_gg, ng * 8ull, cudaMemcpyDeviceToHost, s_wk));
                CK(cudaStreamSynchronize(s_wk));
            }
            for (unsigned i = 0; i < ng; i++) gaps.push_back({first + gp[i], gg[i]});
        }
        CK(cudaDeviceSynchronize());
        t_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    }
    for (u64 r = 0; r < n_runs && !t_wall; r++) {
        const u128 run_lo = start + (u128)r * span;
        const u128 run_hi = std::min(end, run_lo + span);
        const u128 first = run_lo - run_lo % 30;
        const u128 buf_hi = std::min(run_hi + margin, end + margin);
        const u64 n_bytes = (u64)((buf_hi - first + 29) / 30);
        const u64 f_lo = (u64)first; const u32 f_hi = (u32)(first >> 64);
        const Phase ph = phase_make(first);
        CK(cudaMemset(d_cnt, 0, 64));
        CK(cudaEventRecord(e0));
        LAUNCH(k_starts, (n_pr + 255) / 256, TB, 0, d_pr, n_pr, ph, d_st);
        LAUNCH(k_small, GRID, TB, 0, d_bm, n_bytes, d_pr, d_st, n_pr);
        CK(cudaEventRecord(e1));
        const u64 lo_off = (u64)(run_lo - first), hi_off = (u64)(run_hi - first);
        if (mode == "sievetest") {
            const u64 chunk = 1024;
            const u64 n_chunks = (n_bytes + chunk - 1) / chunk;
            LAUNCH(k_testall, (u32)((n_chunks + TB - 1) / TB), TB, 0, d_bm, n_bytes, chunk, lo_off,
                   hi_off, f_lo, f_hi, d_cnt);
        } else if (mode == "walk") {
            const u64 n_slots = n_bytes * 8;
            const u64 own_lo = slot_ge(lo_off), own_hi = slot_ge(hi_off);
            const u64 slice = slice_bytes * 8;
            const u64 n_slices = (own_hi - own_lo + slice - 1) / slice;
            const u64 end_off = (u64)(std::min(buf_hi, end) - first);
            LAUNCH(k_walk, (u32)((n_slices + TB - 1) / TB), TB, 0, d_bm, n_slots, own_lo, own_hi,
                   slice, end_off, G, f_lo, f_hi, d_gp, d_gg, cap, d_cnt);
        } else if (mode == "walk2") {
            const u64 n_slots = n_bytes * 8;
            const u64 own_lo = slot_ge(lo_off), own_hi = slot_ge(hi_off);
            const u64 slice = slice_bytes * 8;
            const u64 n_slices = (own_hi - own_lo + slice - 1) / slice;
            WalkCtx x;
            x.bm = d_bm; x.n_slots = n_slots; x.end_off = (u64)(std::min(buf_hi, end) - first);
            x.G = G; x.f_lo = f_lo; x.f_hi = f_hi; x.cap = cap; x.g_pos = d_gp; x.g_gap = d_gg;
            x.cnt = d_cnt;
            CK(cudaMemset(d_nw, 0, 4));
            LAUNCH(k_wave_init, (u32)((n_slices + TB - 1) / TB), TB, 0, own_lo, own_hi, slice, n_slices,
                   x, d_wa, d_nw);
            unsigned n_live;
            CK(cudaMemcpy(&n_live, d_nw, 4, cudaMemcpyDeviceToHost));
            while (n_live) {
                CK(cudaMemset(d_nw, 0, 4));
                LAUNCH(k_wave, (u32)((n_live + TB - 1) / TB), TB, 0, d_wa, n_live, wave_steps, x, d_wb,
                       d_nw);
                launches++;
                CK(cudaMemcpy(&n_live, d_nw, 4, cudaMemcpyDeviceToHost));
                std::swap(d_wa, d_wb);
            }
        }
        CK(cudaEventRecord(e2));
        CK(cudaEventSynchronize(e2));
        CK(cudaGetLastError());
        float ms1, ms2;
        CK(cudaEventElapsedTime(&ms1, e0, e1)); CK(cudaEventElapsedTime(&ms2, e1, e2));
        t_sieve += ms1 / 1e3; t_work += ms2 / 1e3;
        unsigned long long c[8]; CK(cudaMemcpy(c, d_cnt, 64, cudaMemcpyDeviceToHost));
        tests += c[0]; pass += c[1]; bad += c[2];
        if (mode == "walk" || mode == "walk2") {
            const unsigned ng = (unsigned)std::min<unsigned long long>(c[3], cap);
            CK(cudaMemcpy(gp.data(), d_gp, ng * 8ull, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gg.data(), d_gg, ng * 8ull, cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < ng; i++) gaps.push_back({first + gp[i], gg[i]});
        }
    }
    const double num = (double)length;
    const double tot = t_sieve + t_work;
    if (t_wall) {
        printf("%-10s numbers %.3e  sieve and walk overlapped, wall %.3f s  total %.3f G numbers/s"
               "  tests %.3e (1 per %.0f numbers, %.3e tests/s)", (mode == "walk2" ? "search" : mode.c_str()), num, t_wall,
               num / t_wall / 1e9, (double)tests, tests ? num / tests : 0.0, tests / t_wall);
    } else {
        printf("%-10s numbers %.3e  sieve %.3f s  %s %.3f s  total %.3f G numbers/s",
               mode.c_str(), num, t_sieve, mode == "sieve" ? "-" : "tests", t_work, num / tot / 1e9);
        if (mode != "sieve") printf("  tests %.3e (1 per %.0f numbers, %.3e tests/s)", (double)tests,
                                    tests ? num / tests : 0.0, tests / std::max(t_work, 1e-9));
    }
    if (mode == "sievetest") printf("  pass %llu", pass);
    if (mode == "walk2") printf("  launches %llu", launches);
    printf("\n");
    if (certify) {
        printf("  certify: %llu anchors, strong MR to the first %d prime bases (%s), %.3f s of the wall; "
               "anchors failing: %llu, not stored (buffer full): %llu -> %s\n", anchors, cert_nb,
               cert_proof ? "a proof below 3.317e24" : "NOT a proof above 3.317e24", t_cert_gpu,
               cert_fail, anc_overflow,
               (cert_fail == 0 && anc_overflow == 0 && bad == 0 && cert_proof) ? "gap list exact and complete"
                                                                               : "NOT certified");
        for (auto &v : cert_bad)
            printf("    base-2 pseudoprime taken by the walk, marked composite and the run walked again: %s\n",
                   str128(v).c_str());
    }
    if (mode == "walk" || mode == "walk2") {
        std::sort(gaps.begin(), gaps.end());
        const auto c0 = std::chrono::steady_clock::now();
        unsigned bad_ends = 0;
        FILE *f = out.empty() ? nullptr : fopen(out.c_str(), "w");
        if (f) fprintf(f, "gap,p1\n");
        for (auto &g : gaps) {
            const bool ok = mr13(g.first) && mr13(g.first + g.second);
            if (!ok) bad_ends++;
            if (f) fprintf(f, "%llu,%s\n", (unsigned long long)g.second, str128(g.first).c_str());
        }
        if (f) fclose(f);
        const double t_cert = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        printf("  gaps >= %llu: %zu, ends failing 13-base MR: %u, walks off the buffer: %llu"
               " (13-base MR of the ends on the CPU: %.3f s)\n",
               (unsigned long long)G, gaps.size(), bad_ends, bad, t_cert);
        /* what the run has proved */
        const u128 psi13 = ((u128)179817ull << 64) | 0x51ADC5B22410A5FDull;   /* 3.317e24 */
        const bool below = end + 4 * (u128)G + 1000000 < psi13;
        if (bad_ends || bad)
            printf("  verdict: some gaps NOT proved (see the counts above)\n");
        else if (below)
            printf("  verdict: every gap listed is proved (ends prime by 13-base MR, a proof below "
                   "3.317e24; inner numbers composite by a sieve factor or a failed Fermat test)\n");
        else
            printf("  verdict: ends are 13-base MR probable primes only (no proof above 3.317e24); "
                   "inner numbers composite by a sieve factor or a failed Fermat test\n");
        if (!certify)
            printf("  completeness (no gap >= %llu missed): not checked; %s\n", (unsigned long long)G,
                   below ? "--certify proves it" : "above 3.317e24 only arcgap_sieve (exact sieve) proves it");
        else if (!cert_proof)
            printf("  completeness: not proved above 3.317e24; arcgap_sieve (exact sieve) proves it\n");
    }
    return 0;
}
