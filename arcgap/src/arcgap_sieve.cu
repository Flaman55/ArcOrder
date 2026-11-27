/* arcgap_sieve.cu -- ArcGap sieve: exact sieve on the GPU of [start, start + length) with the PrimeAtlas
 * v7.4 method, gaps taken straight from the bitmap.
 *
 * Each run of --span numbers is a wheel-30 bitmap in GPU memory (byte b, bit j: first + 30 b +
 * RES[j]; a set bit means composite), sieved in three tiers:
 *   small   primes 7 .. --small-max-1: segmented, in shared memory (k_small);
 *   classic primes up to the gear: generated on the GPU in chunks (the chunk is itself sieved by
 *           k_small), each one marks its multiples in the run (k_medium). Primes below
 *           --seg-q mark the run one L2-sized segment (--seg-bytes) at a time, all of them
 *           per segment, so their dense writes stay in the GPU's L2 cache; larger primes,
 *           with few multiples per run, mark the whole run at once;
 *   gear    every q coprime to 30 from the gear's lowest q to sqrt: the jump gear of engine v7.4
 *           (gear_gpu.cuh, a port checked landing for landing against engine_jump_gear.h).
 *           One thread walks the blocks of one piece of one residue class, as v7.4 does.
 * Then k_scan reads the bitmap: prime count, every gap >= --min-gap, largest gap. Gaps across
 * chunk and run borders are joined on the host, so the result is the exact gap sequence of the
 * range: no primality tests, no pseudoprimes.
 *
 * Outputs in --out: arcgap_sieve_gaps.csv (gap,p1,merit), arcgap_sieve_summary.txt and
 * arcgap_sieve.checkpoint (state after each run; the same command resumes, --restart starts over).
 *
 * License: Apache-2.0
 */
#ifdef EMUL
#include "cuda_emul.h"
#else
#include <cuda_runtime.h>
#define LAUNCH(kernel, grid, block, shmem, ...) kernel<<<(grid), (block), (shmem)>>>(__VA_ARGS__)
#endif
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include "gear_gpu.cuh"

typedef unsigned __int128 u128;
typedef uint64_t u64;
typedef uint32_t u32;

static const char *VERSION = "arcgap_sieve v0.13";
#define SEG_BYTES 32768u              /* shared-memory segment of k_small */
#define SEG_WORDS (SEG_BYTES / 4)
#define SPAN_MAX ((u128)1 << 120)    /* --span max */
/* default run length cap: on an RTX 5070, floor 28, the gear took 45 s for one run of 2.0 .. 2.6e11
 * and 90 s for 2.8e11 with the same work (past ~8.7 GB of bitmap its scattered writes cost 2x) */
#define SPAN_CAP 260000000000ull
#define SCAN_CHUNK 4096u              /* bytes per k_scan thread */
#define NONE64 UINT64_MAX
#define GEAR_PIECES (1u << 20)        /* gear pieces per run (at most) */
#define GEAR_LAUNCH_PIECES (1u << 15) /* pieces per gear launch */
#define GEAR_MIN_BLOCK 16.0          /* shortest gear block worth a setup */

/* ---------------------------------------------------------------- wheel 30 ---------------- */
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

/* Classic tier: qbm is a sieved chunk of q (byte b, bit j: q_base + 30 b + res_of(j); unset =
 * prime). Every prime q in [q_lo, q_hi) marks its multiples in the run's bitmap; its phase is
 * v7.4's phase_rem() and its eight class starts come from wheel_starts(). */
struct MediumMark {
    u32 *bm;
    u64 n_bytes, q;
    unsigned long long n;
    __device__ void operator()(u32 j, u64 x) {
        for (; x < n_bytes; x += q) { mark_bit(bm, x, j); n++; }
    }
};
__global__ void k_medium(const u32 *qbm, u64 q_bytes, u64 q_base, u64 q_lo, u64 q_hi, Phase ph,
                         u32 *bm, u64 n_bytes, unsigned long long *marks) {
    unsigned long long local = 0;
    for (u64 b = (u64)blockIdx.x * blockDim.x + threadIdx.x; b < q_bytes;
         b += (u64)gridDim.x * blockDim.x) {
        u32 free = ~(qbm[b >> 2] >> ((u32)(b & 3) << 3)) & 0xFF;
        while (free) {
            const u32 jq = __ffs(free) - 1;
            free &= free - 1;
            const u64 q = q_base + 30 * b + res_of(jq);
            if (q < q_lo || q >= q_hi) continue;
            MediumMark m = {bm, n_bytes, q, 0};
            wheel_starts(phase_rem(ph, q), q, m);
            local += m.n;
        }
    }
    if (local) atomicAdd(marks, local);
}

struct GearSink {
    u32 *bm;
    u64 n_bytes;
    unsigned long long landings, marked, cand, cyc_setup, cyc_loop, cyc_mark;
    __host__ __device__ void candidates(u64 n) { cand += n; }
    __host__ __device__ void prof(long long setup, long long loop) {
        cyc_setup += (unsigned long long)setup;
        cyc_loop += (unsigned long long)loop;
    }
    /* With -DARC_QFILTER, q with a prime factor s <= 97 (s >= 7, as q is coprime to 30) is
     * skipped: its multiple is a multiple of s, which the small tier has marked already. It
     * saves a memory write for about half of the landings, but a write the thread does not
     * wait for costs less than the 22 divisions (measured at 1e26: 8% slower with the filter). */
    __host__ __device__ static bool small_factor(u64 q) {
        return q % 7 == 0 || q % 11 == 0 || q % 13 == 0 || q % 17 == 0 || q % 19 == 0 ||
               q % 23 == 0 || q % 29 == 0 || q % 31 == 0 || q % 37 == 0 || q % 41 == 0 ||
               q % 43 == 0 || q % 47 == 0 || q % 53 == 0 || q % 59 == 0 || q % 61 == 0 ||
               q % 67 == 0 || q % 71 == 0 || q % 73 == 0 || q % 79 == 0 || q % 83 == 0 ||
               q % 89 == 0 || q % 97 == 0;
    }
    __host__ __device__ void operator()(u64 g, u64 q) {
        landings++;
#ifdef ARC_QFILTER   /* off by default: the writes are cheap, the 22 divisions are not */
        if (small_factor(q)) return;
#else
        (void)q;
#endif
        const u64 b = g / 30;
        const int j = bit_of((u32)(g - 30 * b));
        if (j >= 0 && b < n_bytes) {   /* the multiple is coprime to 30: it has a bit */
#ifdef __CUDA_ARCH__
#ifdef GG_PROFILE
            const long long c0 = clock64();
            mark_bit(bm, b, (u32)j);
            cyc_mark += (unsigned long long)(clock64() - c0);
#else
            mark_bit(bm, b, (u32)j);
#endif
#else
            bm[b >> 2] |= 1u << (((u32)(b & 3) << 3) + (u32)j);
#endif
            marked++;
        }
    }
};

/* Gear tier: thread t walks the blocks of piece t / 8, residue class t % 8, as v7.4's
 * jump_scatter() does (blocks from jump_block_len(), steps kept by jump_block_reuse()). The
 * block factor is chosen per block: f(Q) = min(f_star, sqrt(2 (Q / (2 span) - 1))), so the
 * candidate window, the buffer plus the block's drift span (1 + f^2 / 2), stays below half a
 * turn of Q (v7.2 applies that bound once, to the lowest q, with one f for all blocks). */
__host__ __device__ static inline double gear_f(u64 Q, u64 span, double f_star) {
    const double x = 2.0 * ((double)Q / (2.0 * (double)span) - 1.0);
    const double f_max = x > 0 ? sqrt(x) : 0.0;
    return f_star < f_max ? f_star : f_max;
}
/* Launch b of n_launch takes pieces b, b + n_launch, b + 2 n_launch, ...: every launch gets the
 * same mix of low Q (many short blocks) and high Q (few long ones). */
__global__ void k_gear(u64 g_lo, u64 g_hi, u64 piece_len, u32 launch, u32 n_launch, u32 n_pieces,
                       u64 f_hi, u64 f_lo, u64 span, double f_star, double c0, u32 *bm,
                       u64 n_bytes, unsigned long long *stats) {
    const u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 piece = (t >> 3) * n_launch + launch;
    if (piece >= n_pieces) return;
    const u32 ri = (u32)(t & 7);
    const u64 lo = g_lo + piece * piece_len;
    if (lo >= g_hi) return;
    const u64 hi = g_hi - lo < piece_len ? g_hi : lo + piece_len;
    const u128 first = ((u128)f_hi << 64) | f_lo;
    GearSink sink = {bm, n_bytes, 0, 0, 0, 0, 0, 0};
    gpu_jump_gaps_cache cache = {0, 0, 0, 0};
    u64 Q = lo - lo % 30 + res_of(ri), blocks = 0;
    if (Q < lo) Q += 30;
    while (Q < hi) {
        const u64 J = gpu_jump_block_len(Q, hi, gear_f(Q, span, f_star) * c0);
        gpu_jump_block_steps(first, span, Q, J, sink, &cache);
        Q += 30 * J;
        blocks++;
    }
    atomicAdd(&stats[0], (unsigned long long)blocks);
    atomicAdd(&stats[1], sink.landings);
    atomicAdd(&stats[2], sink.marked);
    atomicAdd(&stats[4], sink.cand);
#ifdef GG_PROFILE
    atomicAdd(&stats[5], sink.cyc_setup);
    atomicAdd(&stats[6], sink.cyc_loop);
    atomicAdd(&stats[7], sink.cyc_mark);
#endif
}

/* Gap scan: thread c reads bytes [c * SCAN_CHUNK, ...); numbers with offset in [lo_off, hi_off)
 * count. Per chunk: first and last prime offset, count, largest inner gap; every inner gap >=
 * min_gap goes to g_pos / g_gap. */
__global__ void k_scan(const u32 *bm, u64 n_bytes, u64 lo_off, u64 hi_off, u64 min_gap,
                       u64 n_chunks, u64 *c_first, u64 *c_last, u64 *c_count, u64 *c_max,
                       u64 *c_maxpos, u64 *g_pos, u64 *g_gap, unsigned *g_n, unsigned g_cap) {
    for (u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x; c < n_chunks;
         c += (u64)gridDim.x * blockDim.x) {
        const u64 b0 = c * SCAN_CHUNK;
        const u64 b1 = n_bytes - b0 < SCAN_CHUNK ? n_bytes : b0 + SCAN_CHUNK;
        u64 prev = NONE64, firstp = NONE64, count = 0, mx = 0, mxpos = NONE64;
        for (u64 w = b0 >> 2; w < (b1 + 3) >> 2; w++) {
            u32 word = bm[w];
            for (u32 k = 0; k < 4; k++) {
                const u64 b = w * 4 + k;
                if (b < b0 || b >= b1) continue;
                u32 free = ~(word >> (k * 8)) & 0xFF;
                while (free) {
                    const u32 j = __ffs(free) - 1;
                    free &= free - 1;
                    const u64 o = 30 * b + res_of(j);
                    if (o < lo_off || o >= hi_off) continue;
                    count++;
                    if (prev != NONE64) {
                        const u64 g = o - prev;
                        if (g > mx) { mx = g; mxpos = prev; }
                        if (g >= min_gap) {
                            const unsigned i = atomicAdd(g_n, 1u);
                            if (i < g_cap) { g_pos[i] = prev; g_gap[i] = g; }
                        }
                    } else {
                        firstp = o;
                    }
                    prev = o;
                }
            }
        }
        c_first[c] = firstp;
        c_last[c] = prev;
        c_count[c] = count;
        c_max[c] = mx;
        c_maxpos[c] = mxpos;
    }
}

/* ---------------------------------------------------------------- host helpers ------------ */
#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__,      \
                    __LINE__);                                                                 \
            exit(2);                                                                           \
        }                                                                                      \
    } while (0)

static std::string u128_str(u128 x) {
    if (!x) return "0";
    char b[48];
    int i = 47;
    b[i] = 0;
    while (x) { b[--i] = (char)('0' + (int)(x % 10)); x /= 10; }
    return std::string(b + i);
}

/* exact integer from "1e22", "2.5e21", "10000", "10**22" */
static int parse_u128(const char *s, u128 *out) {
    std::string t;
    for (const char *p = s; *p; p++) if (*p != '_' && *p != ',') t += *p;
    size_t pp = t.find("**");
    if (pp != std::string::npos) {
        u128 b = 0, r = 1;
        for (size_t i = 0; i < pp; i++) { if (t[i] < '0' || t[i] > '9') return 0; b = b * 10 + (t[i] - '0'); }
        int e = atoi(t.c_str() + pp + 2);
        while (e-- > 0) r *= b;
        *out = r;
        return 1;
    }
    size_t ep = t.find_first_of("eE");
    std::string mant = ep == std::string::npos ? t : t.substr(0, ep);
    int exp = ep == std::string::npos ? 0 : atoi(t.c_str() + ep + 1);
    u128 d = 0;
    int frac = 0, seen_dot = 0;
    for (char ch : mant) {
        if (ch == '.') { seen_dot = 1; continue; }
        if (ch < '0' || ch > '9') return 0;
        d = d * 10 + (ch - '0');
        if (seen_dot) frac++;
    }
    exp -= frac;
    if (exp < 0) {
        for (int i = 0; i < -exp; i++) { if (d % 10) return 0; d /= 10; }
    } else {
        for (int i = 0; i < exp; i++) d *= 10;
    }
    *out = d;
    return 1;
}

static u64 isqrt_u128(u128 n) {
    u64 r = (u64)sqrtl((long double)n);
    while ((u128)r * r > n) r--;
    while ((u128)(r + 1) * (r + 1) <= n) r++;
    return r;
}

static std::vector<u32> primes_7_to(u64 lim) {   /* primes 7 <= p < lim */
    std::vector<char> s(lim + 1, 1);
    std::vector<u32> out;
    for (u64 i = 2; i * i <= lim; i++)
        if (s[i]) for (u64 k = i * i; k <= lim; k += i) s[k] = 0;
    for (u64 i = 7; i < lim; i++) if (s[i]) out.push_back((u32)i);
    return out;
}

/* lowest q of the gear (engine_jump_gear.h jump_gear_from(), host side) */
static u64 gear_from_host(u128 first, u64 span, u64 jump_from) {
    const u128 first_max = ((u128)0 - 1) / 30;
    if (!jump_from || first > first_max || span > ((u64)1 << 48)) return NONE64;
    u128 lowest = (first >> 62) + 1;
    if ((u128)2 * span > lowest) lowest = (u128)2 * span;
    if ((u128)jump_from > lowest) lowest = jump_from;
    return (lowest >> 64) ? NONE64 : (u64)lowest;
}

/* deterministic Miller-Rabin (13 bases, Sorenson-Webster bound) for the --verify samples;
 * slow (shift-add multiplication), fine for a few thousand numbers */
static u128 addmod(u128 a, u128 b, u128 n) { return a >= n - b ? a - (n - b) : a + b; }
static u128 mulmod(u128 a, u128 b, u128 n) {
    u128 r = 0;
    a %= n;
    while (b) { if (b & 1) r = addmod(r, a, n); a = addmod(a, a, n); b >>= 1; }
    return r;
}
static u128 powmod(u128 a, u128 e, u128 n) {
    u128 r = 1;
    a %= n;
    while (e) { if (e & 1) r = mulmod(r, a, n); a = mulmod(a, a, n); e >>= 1; }
    return r;
}
static int is_prime_mr13(u128 n) {
    static const u32 B[13] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    if (n < 2) return 0;
    for (u32 b : B) if (n % b == 0) return n == b;
    u128 d = n - 1;
    int s = 0;
    while (!(d & 1)) { d >>= 1; s++; }
    for (u32 b : B) {
        u128 x = powmod(b, d, n);
        if (x == 1 || x == n - 1) continue;
        int ok = 0;
        for (int r = 1; r < s; r++) { x = mulmod(x, x, n); if (x == n - 1) { ok = 1; break; } }
        if (!ok) return 0;
    }
    return 1;
}

struct Totals {
    u128 prev = 0;          /* last prime so far, 0 = none yet */
    u64 primes = 0, gaps = 0, listed = 0, max_gap = 0;
    u128 max_p1 = 0;
    double t_small = 0, t_classic = 0, t_gear = 0, t_scan = 0;
    unsigned long long gear_blocks = 0, gear_landings = 0, gear_marked = 0, classic_marks = 0;
};

static void usage() {
    fprintf(stderr,
            "usage: arcgap_sieve --start N --length L [--min-gap G | --min-gap auto [--merit M]]\n"
            "       [--out DIR] [--span S | --span max]\n"
            "       [--small-max P] [--gear-factor F | --gear-cost-ratio R]\n"
            "       [--gear-from Q | --gear-start-ratio RS | --gear-start-frac X | --no-gear]\n"
            "       [--seg-q Q] [--seg-bytes B] [--verify K] [--restart] [--bitmap-out FILE] [--plan]\n"
            "  --bitmap-out FILE: also write the wheel-30 bitmap of [start, start + length) to FILE,\n"
            "  PrimeAtlas's layout (byte b, bit j: base + 30 b + {1,7,11,13,17,19,23,29}[j], base =\n"
            "  start rounded down to 30; a set bit means composite), for its PGS2 window writer\n"
            "  --span: numbers per GPU run; default: the longest run device memory holds, at most\n"
            "  2.6e11; max: the longest run device memory holds (on high floors a long run is much\n"
            "  faster: each run pays the gear once per prime up to sqrt(end))\n"
            "  --plan: print the longest run that fits (span_fit) and the free device memory, then exit\n");
    exit(1);
}

int main(int argc, char **argv) {
    u128 start = 0, length = 0, span_arg = 0;
    u64 min_gap = 1000, small_max = 65536, gear_from_arg = 0, verify = 0;
    int min_gap_auto = 0;
    std::string bitmap_out;   /* --bitmap-out: the run bitmaps, joined, in PrimeAtlas's layout */
    double merit = 20.5;   /* --min-gap auto: the smallest even G >= merit ln(start) */
    u64 seg_q = NONE64, seg_bytes = (u64)1 << 24;  /* classic primes < seg_q: L2 segments */
    double gear_factor = 0.0, gear_cost_ratio = 1280.0;  /* 0 = automatic block factor */
    double gear_start_ratio = 320.0; /* automatic gear start: v7.2's rule with this cost ratio */
    double gear_start_frac = 0.0;    /* or L * this, under the start above (0 = off) */
    int no_gear = 0, restart = 0, have_start = 0, have_len = 0, plan = 0;
    std::string out = ".";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> const char * { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "--start") { if (!parse_u128(val(), &start)) usage(); have_start = 1; }
        else if (a == "--length") { if (!parse_u128(val(), &length)) usage(); have_len = 1; }
        else if (a == "--span") {
            const std::string v = val();
            if (v == "max") span_arg = SPAN_MAX; else if (!parse_u128(v.c_str(), &span_arg)) usage();
        }
        else if (a == "--min-gap") {
            const std::string g = val();
            if (g == "auto") min_gap_auto = 1; else min_gap = strtoull(g.c_str(), 0, 10);
        }
        else if (a == "--merit") merit = atof(val());
        else if (a == "--bitmap-out") bitmap_out = val();
        else if (a == "--out") out = val();
        else if (a == "--small-max") small_max = strtoull(val(), 0, 10);
        else if (a == "--seg-q") { u128 v; if (!parse_u128(val(), &v)) usage(); seg_q = (u64)v; }
        else if (a == "--seg-bytes") { u128 v; if (!parse_u128(val(), &v)) usage(); seg_bytes = (u64)v; }
        else if (a == "--gear-factor") gear_factor = atof(val());
        else if (a == "--gear-cost-ratio") gear_cost_ratio = atof(val());
        else if (a == "--gear-start-frac") gear_start_frac = atof(val());
        else if (a == "--gear-start-ratio") gear_start_ratio = atof(val());
        else if (a == "--gear-from") { u128 g; if (!parse_u128(val(), &g)) usage(); gear_from_arg = (u64)g; }
        else if (a == "--no-gear") no_gear = 1;
        else if (a == "--verify") verify = strtoull(val(), 0, 10);
        else if (a == "--restart") restart = 1;
        else if (a == "--plan") plan = 1;
        else usage();
    }
    if (!have_start || !have_len || length == 0) usage();
    if (min_gap_auto) {
        min_gap = (u64)ceill(merit * logl((long double)start));
        min_gap += min_gap & 1;
    }
    const u128 end = start + length;
    /* runs of at most --span numbers, all of about the same length (no short tail run:
     * a tiny buffer would leave the gear with blocks of one q) */
    const u64 unit = 30 * SEG_BYTES;
    const u64 L_max0 = isqrt_u128(end - 1) + 1;
    /* device memory first: --span max takes the longest run that fits, any span is checked */
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
#ifndef EMUL
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));   /* reserves its memory: query after */
#endif
    size_t mem_free, mem_total;
    CK(cudaMemGetInfo(&mem_free, &mem_total));
    const u64 table_n_est = (u64)(1.3 * (double)std::max<u64>(small_max, isqrt_u128(L_max0) + 2) /
                                  std::max(1.0, log((double)std::max<u64>(small_max, isqrt_u128(L_max0) + 2))));
    const u64 fixed_bytes = table_n_est * 132 + ((u64)1 << 25) + ((u64)1 << 20) * 16 + ((u64)768 << 20);
    const double bytes_per_number = (1.0 + 40.0 / SCAN_CHUNK) / 30.0;
    const u64 span_fit = mem_free > fixed_bytes ? (u64)((mem_free - fixed_bytes) / bytes_per_number) : 0;
    if (plan) {   /* --plan: only report the longest run that fits, e.g. for a coordinator */
        printf("span_fit %llu\nmem_free %llu\n", (unsigned long long)span_fit, (unsigned long long)mem_free);
        return 0;
    }
    /* a run resumed from a checkpoint keeps the span it was started with */
    if (span_arg == 0 && !restart) {
        FILE *f = fopen((out + "/arcgap_sieve.checkpoint").c_str(), "r");
        if (f) {
            char line[1024];
            while (fgets(line, sizeof line, f)) {
                const char *q = strstr(line, " span=");
                if (strncmp(line, "params=", 7) == 0 && q) span_arg = (u128)strtoull(q + 6, 0, 10);
            }
            fclose(f);
        }
    }
    /* default: the longest run that fits in device memory, at most SPAN_CAP; each run pays the
     * gear once per prime up to sqrt(end), so on high floors a long run is much faster */
    const u64 len_cap = (u64)std::min<u128>(length + unit, (u128)NONE64);
    u64 span_max = span_arg == SPAN_MAX ? std::min<u64>(span_fit, len_cap)
                 : span_arg ? (u64)span_arg : std::min<u64>(std::min<u64>(span_fit, SPAN_CAP + unit - 1), len_cap);
    span_max -= span_max % unit;
    if (span_max == 0) span_max = unit;
    const u64 n_runs = (u64)((length + span_max - 1) / span_max);
    u64 span_n = (u64)((length + n_runs - 1) / n_runs);
    span_n = (span_n + unit - 1) / unit * unit;
    if (span_n > span_fit) {
        fprintf(stderr, "error: a run of %llu numbers needs about %.2f GB of device memory, %.2f GB is free;"
                " the longest run that fits is about %llu (--span max)\n", (unsigned long long)span_n,
                (fixed_bytes + span_n * bytes_per_number) / 1e9, mem_free / 1e9, (unsigned long long)span_fit);
        return 1;
    }
    const u64 L_max = L_max0;
    if (start <= (u128)L_max + 30) {
        fprintf(stderr, "error: start must exceed sqrt(start + length) + 30\n");
        return 1;
    }
    seg_bytes -= seg_bytes % 4;               /* segments start on a word of the bitmap */
    /* default seg_q = 16 seg_bytes: a q up to there still lands in each segment about twice
     * (a segment holds 30 seg_bytes numbers); above it most q never land in a segment, but
     * each one pays its phase once per segment. Measured on an RTX 5070, floors 22-28: 2^28
     * with 16 MB segments best; segmenting all classic q is 10-20x slower. */
    if (seg_q == NONE64) seg_q = 16 * seg_bytes;
    if (seg_bytes == 0) seg_q = 0;            /* --seg-q 0 or --seg-bytes 0: no segments */
    if (small_max < 1000) small_max = 1000;   /* >= 98: the gear skips q with a factor <= 97 */


    /* the classic tier needs primes up to its top; their chunks need primes up to sqrt of it */
    const u64 classic_top_max = L_max;   /* worst case: gear off */
    const u64 table_max = std::max<u64>(small_max, isqrt_u128(classic_top_max) + 2);
    std::vector<u32> table = primes_7_to(table_max);
    const u64 q_chunk_bytes = (u64)1 << 25;                 /* 1.0e9 q per chunk */

    const u64 n_bytes_max = span_n / 30 + 2;
    const u64 n_chunks_max = (n_bytes_max + SCAN_CHUNK - 1) / SCAN_CHUNK;
    const unsigned g_cap = 1u << 20;
    u32 *d_bm, *d_qbm, *d_pr;
    u64 *d_st, *d_qst, *d_cf, *d_cl, *d_cc, *d_cm, *d_cmp, *d_gp, *d_gg;
    unsigned *d_gn;
    unsigned long long *d_stats;
    CK(cudaMalloc(&d_bm, ((n_bytes_max + 3) / 4) * 4));
    CK(cudaMalloc(&d_qbm, ((q_chunk_bytes + 3) / 4) * 4));
    CK(cudaMalloc(&d_pr, table.size() * 4 + 4));
    CK(cudaMalloc(&d_st, table.size() * 64 + 64));
    CK(cudaMalloc(&d_qst, table.size() * 64 + 64));
    CK(cudaMalloc(&d_cf, n_chunks_max * 8));
    CK(cudaMalloc(&d_cl, n_chunks_max * 8));
    CK(cudaMalloc(&d_cc, n_chunks_max * 8));
    CK(cudaMalloc(&d_cm, n_chunks_max * 8));
    CK(cudaMalloc(&d_cmp, n_chunks_max * 8));
    CK(cudaMalloc(&d_gp, (u64)g_cap * 8));
    CK(cudaMalloc(&d_gg, (u64)g_cap * 8));
    CK(cudaMalloc(&d_gn, 4));
    CK(cudaMalloc(&d_stats, 8 * 8));
    CK(cudaMemcpy(d_pr, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    std::vector<u64> cf(n_chunks_max), cl(n_chunks_max), cc(n_chunks_max), cm(n_chunks_max),
        cmp(n_chunks_max), gp(g_cap), gg(g_cap);
    std::vector<uint8_t> host_bm;

    cudaEvent_t ev[6], ev_c, ev_g, ev_m;
    for (auto &e : ev) CK(cudaEventCreate(&e));
    CK(cudaEventCreate(&ev_c));
    CK(cudaEventCreate(&ev_g));
    CK(cudaEventCreate(&ev_m));
#ifdef EMUL
    const u32 TB = 1, GRID_SMALL = 4, GRID_LIN = 4;
#else
    const u32 TB = 256, GRID_SMALL = (u32)prop.multiProcessorCount * 8,
              GRID_LIN = (u32)prop.multiProcessorCount * 64;
#endif

    /* ---- checkpoint ---- */
    char params[512];
    snprintf(params, sizeof params, "start=%s length=%s min_gap=%llu span=%llu small_max=%llu "
             "gear=%s factor=%.6g ratio=%.6g gear_from=%llu start_frac=%.6g start_ratio=%.6g", u128_str(start).c_str(),
             u128_str(length).c_str(), (unsigned long long)min_gap,
             (unsigned long long)span_n, (unsigned long long)small_max,
             no_gear ? "off" : "on", gear_factor, gear_cost_ratio, (unsigned long long)gear_from_arg,
             gear_start_frac, gear_start_ratio);
    const std::string ck_path = out + "/arcgap_sieve.checkpoint";
    const std::string gaps_path = out + "/arcgap_sieve_gaps.csv";
    Totals T;
    u64 next_run = 0;
    if (!restart) {
        FILE *f = fopen(ck_path.c_str(), "r");
        if (f) {
            char line[1024];
            std::string p;
            long gaps_bytes = 0;
            while (fgets(line, sizeof line, f)) {
                std::string l = line;
                if (!l.empty() && l.back() == '\n') l.pop_back();
                size_t eq = l.find('=');
                if (eq == std::string::npos) continue;
                std::string k = l.substr(0, eq), v = l.substr(eq + 1);
                if (k == "params") p = v;
                else if (k == "next_run") next_run = strtoull(v.c_str(), 0, 10);
                else if (k == "prev") parse_u128(v.c_str(), &T.prev);
                else if (k == "primes") T.primes = strtoull(v.c_str(), 0, 10);
                else if (k == "gaps") T.gaps = strtoull(v.c_str(), 0, 10);
                else if (k == "listed") T.listed = strtoull(v.c_str(), 0, 10);
                else if (k == "max_gap") T.max_gap = strtoull(v.c_str(), 0, 10);
                else if (k == "max_p1") parse_u128(v.c_str(), &T.max_p1);
                else if (k == "gaps_bytes") gaps_bytes = atol(v.c_str());
                else if (k == "t_small") T.t_small = atof(v.c_str());
                else if (k == "t_classic") T.t_classic = atof(v.c_str());
                else if (k == "t_gear") T.t_gear = atof(v.c_str());
                else if (k == "t_scan") T.t_scan = atof(v.c_str());
            }
            fclose(f);
            if (p != params) {
                fprintf(stderr, "error: checkpoint was made with other settings; rerun with --restart\n");
                return 1;
            }
            if (truncate(gaps_path.c_str(), gaps_bytes) != 0) {
                fprintf(stderr, "error: cannot truncate %s\n", gaps_path.c_str());
                return 1;
            }
            printf("[*] resuming at run %llu of %llu\n", (unsigned long long)next_run + 1,
                   (unsigned long long)n_runs);
        }
    }
    if (next_run == 0) {
        FILE *g = fopen(gaps_path.c_str(), "w");
        if (!g) { fprintf(stderr, "error: cannot write %s\n", gaps_path.c_str()); return 1; }
        fprintf(g, "gap,p1,merit\n");
        fclose(g);
        T = Totals();
    }

    printf("[*] %s on %s (%d SMs, %.1f GB, %.1f GB free)\n", VERSION, prop.name,
           prop.multiProcessorCount, prop.totalGlobalMem / 1e9, mem_free / 1e9);
    printf("[*] range [%s, %s), %llu run(s) of %llu numbers, min gap %llu, small primes < %llu, "
           "gear %s (block factor %s)\n", u128_str(start).c_str(), u128_str(end).c_str(),
           (unsigned long long)n_runs, (unsigned long long)span_n, (unsigned long long)min_gap,
           (unsigned long long)small_max, no_gear ? "off" : "on",
           gear_factor > 0 ? std::to_string(gear_factor).c_str() : ("auto, cost ratio " + std::to_string((int)gear_cost_ratio)).c_str());
    fflush(stdout);

    /* --bitmap-out: one file of buffer_bytes(start, end) bytes, PrimeAtlas's wheel30_layout:
     * byte b covers [base + 30 b, base + 30 b + 30), base = start rounded down to 30. Every run
     * copies the bytes covering [run_lo, run_hi) to its place; a byte shared by two runs is
     * correct in both (each run's bitmap is exact over its whole buffer, margin included). */
    unsigned char *bmap = nullptr;
    u64 bmap_len = 0;
    const u128 bmap_base = start - start % 30;
    if (!bitmap_out.empty()) {
        bmap_len = (u64)((end - bmap_base + 29) / 30);
        const int fd = open(bitmap_out.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0 || ftruncate(fd, (off_t)bmap_len) != 0) {
            fprintf(stderr, "error: cannot create %s (%llu bytes)\n", bitmap_out.c_str(), (unsigned long long)bmap_len);
            return 1;
        }
        void *m = mmap(nullptr, bmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) { fprintf(stderr, "error: cannot map %s\n", bitmap_out.c_str()); return 1; }
        bmap = (unsigned char *)m;
    }

    std::mt19937_64 rng(42);
    const double ln_start = logl((long double)start);
    auto wall0 = std::chrono::steady_clock::now();

    for (u64 r = next_run; r < n_runs; r++) {
        const u128 run_lo = start + (u128)r * span_n;
        const u128 run_hi = std::min(end, run_lo + span_n);
        const u128 first = run_lo - run_lo % 30;
        const u64 n_bytes = (u64)((run_hi - first + 29) / 30);
        const u64 span_buf = 30 * n_bytes;
        const u64 lo_off = (u64)(run_lo - first), hi_off = (u64)(run_hi - first);
        const u64 L = isqrt_u128(run_hi - 1) + 1;            /* sieving primes < L */
        const u64 f_hi = (u64)(first >> 64), f_lo = (u64)first;
        const u64 small_top = std::min<u64>(small_max, L);
        const u32 n_win = (u32)(std::lower_bound(table.begin(), table.end(), (u32)std::min<u64>(small_top, 0xFFFFFFFFu)) - table.begin());

        /* gear range [g_lo, L), classic range [small_top, min(L, g_lo)).
         * Block factor: --gear-factor, or f* = (30 R / (span c0))^(1/3), c0 = sqrt(span / (2
         * first)), which minimizes per q  setup / J + candidates: R is the cost of one block
         * setup in candidate checks (--gear-cost-ratio, measured on the GPU). The gear starts
         * at v7.2's 2 span (1 + f*^2 / 2) or at --gear-from (not below 2 span, one multiple at
         * most), raised to the first Q whose block has GEAR_MIN_BLOCK q. */
        const double c0 = sqrt((double)span_buf / (2.0 * (double)first));
        double f_star = gear_factor > 0 ? gear_factor
                                         : cbrt(30.0 * gear_cost_ratio / ((double)span_buf * c0));
        f_star = std::min(64.0, std::max(0.05, f_star));
        u64 g_lo = NONE64;
        if (!no_gear) {
            /* v7.2's start, 2 span (1 + f*^2 / 2): from there every block has its full length
             * (below it f(Q) < f* and blocks shrink to a few q, each paying a whole setup;
             * measured at 1e26: 1.24 ns per candidate near 2 span, 0.1 ns from 2e11 up) */
            const u64 v72_from = (u64)(2.0 * (double)span_buf * (1.0 + f_star * f_star / 2.0)) + 1;
            /* The block length and the start are set apart: f* comes from --gear-cost-ratio R
             * (default 1280), the start from v7.2's rule with --gear-start-ratio RS (default
             * 320: v0.11's start), never above v7.2's start for f* itself; between the two the
             * per-block f(Q) keeps every block's window safe. Measured on an RTX 5070 (one full
             * run per floor): R 1280 with v0.11's start is 13-18% faster on floors 26-28; a
             * start tied to L (L / 50) was 23-41% slower on floors 24-25, where it falls near
             * 2 span and the blocks there are short. --gear-start-frac X: L * X instead, under
             * the start above. */
            u64 auto_from = v72_from;
            {
                const double f_s = std::min(f_star, std::min(64.0, std::max(0.05,
                    cbrt(30.0 * gear_start_ratio / ((double)span_buf * c0)))));
                const u64 rs_from = (u64)(2.0 * (double)span_buf * (1.0 + f_s * f_s / 2.0)) + 1;
                if (rs_from < auto_from) auto_from = rs_from;
            }
            if (gear_start_frac > 0) {
                const u64 frac_from = (u64)(gear_start_frac * (double)L);
                if (frac_from < auto_from) auto_from = std::max<u64>(frac_from, 1);
            }
            g_lo = gear_from_host(first, span_buf, gear_from_arg ? gear_from_arg : auto_from);
            if (g_lo != NONE64 && g_lo < small_top) g_lo = small_top;
            if (g_lo != NONE64 && g_lo < L) {
                auto J_of = [&](u64 Q) { return (double)Q * gear_f(Q, span_buf, f_star) * c0 / 30.0; };
                if (J_of(L) < GEAR_MIN_BLOCK) g_lo = NONE64;
                else if (J_of(g_lo) < GEAR_MIN_BLOCK) {
                    u64 lo_q = g_lo, hi_q = L;            /* J_of(lo_q) < min <= J_of(hi_q) */
                    while (hi_q - lo_q > 1) {
                        const u64 mid = lo_q + (hi_q - lo_q) / 2;
                        if (J_of(mid) < GEAR_MIN_BLOCK) lo_q = mid; else hi_q = mid;
                    }
                    g_lo = hi_q;
                }
            }
        }
        const u64 classic_hi = std::min(L, g_lo);
        CK(cudaMemset(d_stats, 0, 64));
        CK(cudaEventRecord(ev[0]));
        /* small tier */
        const Phase ph = phase_make(first);
        if (n_win) LAUNCH(k_starts, (n_win + 255) / 256, TB, 0, d_pr, n_win, ph, d_st);
        LAUNCH(k_small, GRID_SMALL, TB, 0, d_bm, n_bytes, d_pr, d_st, n_win);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev[1]));
        /* classic tier: t_gen = sieving the q chunks, t_mark = marking their primes' multiples */
        double t_gen = 0, t_mark = 0;
        for (u64 a = small_top - small_top % 30, q_end; a < classic_hi; a = q_end) {
            /* a chunk must start above the square root of its end, so that no sieving prime
             * of the chunk lies inside it; inner chunk ends are multiples of 30 */
            q_end = std::min<u64>(a + 30 * q_chunk_bytes, a < ((u64)1 << 32) ? a * a : NONE64);
            if (q_end >= classic_hi) q_end = classic_hi;
            else q_end -= q_end % 30;
            const u64 q_bytes = (q_end - a + 29) / 30;
            const u64 sq = isqrt_u128(q_end - 1);
            const u32 n_q = (u32)(std::upper_bound(table.begin(), table.end(), (u32)sq) - table.begin());
            CK(cudaEventRecord(ev_c));
            if (n_q) LAUNCH(k_starts, (n_q + 255) / 256, TB, 0, d_pr, n_q, phase_make(a), d_qst);
            LAUNCH(k_small, GRID_SMALL, TB, 0, d_qbm, q_bytes, d_pr, d_qst, n_q);
            CK(cudaEventRecord(ev_g));
            /* q below seg_q: segment by segment (the segment's phase is that of its first
             * number, so k_medium marks it as a bitmap of its own); the rest: the whole run */
            const u64 q_lo = std::max(a, small_top), q_mid = std::min(q_end, std::max(q_lo, seg_q));
            if (q_lo < q_mid)
                for (u64 b0 = 0; b0 < n_bytes; b0 += seg_bytes) {
                    const u64 len = std::min(seg_bytes, n_bytes - b0);
                    LAUNCH(k_medium, GRID_LIN, TB, 0, d_qbm, q_bytes, a, q_lo, q_mid,
                           phase_make(first + (u128)30 * b0), d_bm + b0 / 4, len, d_stats + 3);
                }
            if (q_mid < q_end)
                LAUNCH(k_medium, GRID_LIN, TB, 0, d_qbm, q_bytes, a, q_mid, q_end, ph, d_bm, n_bytes,
                       d_stats + 3);
            CK(cudaEventRecord(ev_m));
            CK(cudaEventSynchronize(ev_m));
            float g_ms, m_ms;
            CK(cudaEventElapsedTime(&g_ms, ev_c, ev_g));
            CK(cudaEventElapsedTime(&m_ms, ev_g, ev_m));
            t_gen += g_ms / 1e3;
            t_mark += m_ms / 1e3;
            CK(cudaGetLastError());
        }
        CK(cudaEventRecord(ev[2]));
        /* gear tier */
        if (g_lo < L) {
            /* many short pieces, interleaved over launches of GEAR_LAUNCH_PIECES pieces (8
             * threads each): enough threads to fill the GPU, each launch short (a display GPU
             * under Windows/WSL stops kernels that run ~2 s) */
            const u64 width = L - g_lo;
            const u32 n_pieces = (u32)std::min<u64>(GEAR_PIECES, std::max<u64>(1, width / 3000));
            const u64 piece_len = (width + n_pieces - 1) / n_pieces;
            const u32 n_launch = (n_pieces + GEAR_LAUNCH_PIECES - 1) / GEAR_LAUNCH_PIECES;
            for (u32 b = 0; b < n_launch; b++) {
                const u64 pieces_here = (n_pieces - b + n_launch - 1) / n_launch;
                const u64 threads = pieces_here * 8;
                LAUNCH(k_gear, (threads + TB - 1) / TB, TB, 0, g_lo, L, piece_len, b, n_launch,
                       n_pieces, f_hi, f_lo, span_buf, f_star, c0, d_bm, n_bytes, d_stats);
                CK(cudaGetLastError());
#ifndef EMUL
                CK(cudaDeviceSynchronize());
#endif
            }
        }
        CK(cudaEventRecord(ev[3]));
        /* scan */
        const u64 n_chunks = (n_bytes + SCAN_CHUNK - 1) / SCAN_CHUNK;
        CK(cudaMemset(d_gn, 0, 4));
        LAUNCH(k_scan, (n_chunks + TB - 1) / TB, TB, 0, d_bm, n_bytes, lo_off, hi_off, min_gap,
               n_chunks, d_cf, d_cl, d_cc, d_cm, d_cmp, d_gp, d_gg, d_gn, g_cap);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev[4]));
        CK(cudaEventSynchronize(ev[4]));
        CK(cudaDeviceSynchronize());
        if (bmap) {                                 /* this run's bytes to the bitmap file */
            const u64 at = (u64)((first - bmap_base) / 30);
            const u64 nb = std::min<u64>((u64)((run_hi - 1 - first) / 30) + 1, bmap_len - at);
            CK(cudaMemcpy(bmap + at, d_bm, nb, cudaMemcpyDeviceToHost));
        }

        float ms[4];
        for (int k = 0; k < 4; k++) CK(cudaEventElapsedTime(&ms[k], ev[k], ev[k + 1]));
        unsigned gn;
        unsigned long long st[8];
        CK(cudaMemcpy(&gn, d_gn, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(st, d_stats, 64, cudaMemcpyDeviceToHost));
        if (gn > g_cap) {
            fprintf(stderr, "error: more than %u gaps >= %llu in one run; raise --min-gap "
                    "(the checkpoint stays at the previous run)\n", g_cap, (unsigned long long)min_gap);
            return 1;
        }
        CK(cudaMemcpy(cf.data(), d_cf, n_chunks * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cl.data(), d_cl, n_chunks * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cc.data(), d_cc, n_chunks * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cm.data(), d_cm, n_chunks * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cmp.data(), d_cmp, n_chunks * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gp.data(), d_gp, (u64)gn * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gg.data(), d_gg, (u64)gn * 8, cudaMemcpyDeviceToHost));

        /* join: inner gaps from the device, gaps between chunks (and runs) here */
        std::vector<std::pair<u128, u64>> rows;
        u64 run_primes = 0;
        for (unsigned i = 0; i < gn; i++) rows.push_back({first + gp[i], gg[i]});
        for (u64 k = 0; k < n_chunks; k++) {
            if (!cc[k]) continue;
            run_primes += cc[k];
            T.gaps += cc[k] - 1;
            if (cm[k] > T.max_gap) { T.max_gap = cm[k]; T.max_p1 = first + cmp[k]; }
            const u128 pf = first + cf[k];
            if (T.prev) {
                const u64 g = (u64)(pf - T.prev);
                T.gaps++;
                if (g > T.max_gap) { T.max_gap = g; T.max_p1 = T.prev; }
                if (g >= min_gap) rows.push_back({T.prev, g});
            }
            T.prev = first + cl[k];
        }
        T.primes += run_primes;
        std::sort(rows.begin(), rows.end());
        FILE *g = fopen(gaps_path.c_str(), "a");
        for (auto &row : rows)
            fprintf(g, "%llu,%s,%.6f\n", (unsigned long long)row.second, u128_str(row.first).c_str(),
                    (double)row.second / (double)logl((long double)row.first));
        fflush(g);
        long gaps_bytes = ftell(g);
        fclose(g);
        T.listed += rows.size();
        T.t_small += ms[0] / 1e3;
        T.t_classic += ms[1] / 1e3;
        T.t_gear += ms[2] / 1e3;
        T.t_scan += ms[3] / 1e3;
        T.gear_blocks += st[0];
        T.gear_landings += st[1];
        T.gear_marked += st[2];
        T.classic_marks += st[3];

        /* optional check: sampled unset bits must be prime, sampled set bits composite */
        u64 v_bad = 0;
        if (verify) {
            host_bm.resize(((n_bytes + 3) / 4) * 4);
            CK(cudaMemcpy(host_bm.data(), d_bm, host_bm.size(), cudaMemcpyDeviceToHost));
            u64 want_p = verify, want_c = verify, tries = 0;
            while ((want_p || want_c) && tries < 200 * verify) {
                tries++;
                const u64 b = rng() % n_bytes;
                const u32 j = (u32)(rng() % 8);
                const u64 o = 30 * b + res_of(j);
                if (o < lo_off || o >= hi_off) continue;
                const int set = (host_bm[b] >> j) & 1;
                if (set && !want_c) continue;
                if (!set && !want_p) continue;
                const int pr = is_prime_mr13(first + o);
                if (set) { want_c--; if (pr) v_bad++; }
                else { want_p--; if (!pr) v_bad++; }
            }
        }

        const double t_run = (ms[0] + ms[1] + ms[2] + ms[3]) / 1e3;
        const u64 numbers = (u64)(run_hi - run_lo);
        printf("[+] run %llu/%llu: small %.3f s, classic %.3f s (gen %.3f, mark %.3f, %.2fG marks; primes %llu..%llu), gear %.3f s "
               "(q %s..%llu, f* %.2f, %.3gG blocks, %.3gG candidates, %.3gG landings), scan %.3f s | %.2f G/s | primes %llu, "
               "gaps >= %llu so far %llu%s\n",
               (unsigned long long)r + 1, (unsigned long long)n_runs, ms[0] / 1e3, ms[1] / 1e3,
               t_gen, t_mark, st[3] / 1e9, (unsigned long long)small_top, (unsigned long long)classic_hi, ms[2] / 1e3,
               g_lo < L ? std::to_string(g_lo).c_str() : "-", (unsigned long long)L, f_star,
               st[0] / 1e9, st[4] / 1e9, st[1] / 1e9, ms[3] / 1e3, numbers / t_run / 1e9, (unsigned long long)run_primes,
               (unsigned long long)min_gap, (unsigned long long)T.listed,
               verify ? (v_bad ? "  VERIFY FAILED" : "  verify ok") : "");
        fflush(stdout);
#ifdef GG_PROFILE
        if (st[5] + st[6]) {
            const double tot = (double)(st[5] + st[6]);
            printf("    gear SM cycles: block setup %.1f%%, candidate loop %.1f%% (of which memory "
                   "writes %.1f%%); per block %.0f setup cycles, per candidate %.0f loop cycles\n",
                   100.0 * st[5] / tot, 100.0 * st[6] / tot, 100.0 * st[7] / tot,
                   (double)st[5] / std::max<double>(1, st[0]), (double)st[6] / std::max<double>(1, st[4]));
        }
#endif
        if (v_bad) {
            fprintf(stderr, "error: %llu sampled numbers disagree with MR; stopping\n",
                    (unsigned long long)v_bad);
            return 3;
        }

        /* checkpoint */
        const std::string tmp = ck_path + ".tmp";
        FILE *f = fopen(tmp.c_str(), "w");
        fprintf(f, "params=%s\nnext_run=%llu\nprev=%s\nprimes=%llu\ngaps=%llu\nlisted=%llu\n"
                "max_gap=%llu\nmax_p1=%s\ngaps_bytes=%ld\nt_small=%.6f\nt_classic=%.6f\n"
                "t_gear=%.6f\nt_scan=%.6f\n", params, (unsigned long long)r + 1,
                u128_str(T.prev).c_str(), (unsigned long long)T.primes, (unsigned long long)T.gaps,
                (unsigned long long)T.listed, (unsigned long long)T.max_gap,
                u128_str(T.max_p1).c_str(), gaps_bytes, T.t_small, T.t_classic, T.t_gear, T.t_scan);
        fflush(f);
        fclose(f);
        rename(tmp.c_str(), ck_path.c_str());
    }

    const double t_gpu = T.t_small + T.t_classic + T.t_gear + T.t_scan;
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    char buf[4096];
    snprintf(buf, sizeof buf,
             "%s\nrange               [%s, %s)\nnumbers             %s\nprimes              %llu\n"
             "gaps                %llu\ngaps >= %-11llu %llu\nlargest gap         %llu after %s\n"
             "GPU time            %.2f s (%.2f G numbers/s): small %.2f, classic %.2f, gear %.2f, "
             "scan %.2f\nwall time (this session) %.1f s\n",
             VERSION, u128_str(start).c_str(), u128_str(end).c_str(), u128_str(length).c_str(),
             (unsigned long long)T.primes, (unsigned long long)T.gaps, (unsigned long long)min_gap,
             (unsigned long long)T.listed, (unsigned long long)T.max_gap,
             u128_str(T.max_p1).c_str(), t_gpu, (double)length / t_gpu / 1e9, T.t_small,
             T.t_classic, T.t_gear, T.t_scan, wall);
    (void)ln_start;
    printf("\n%s", buf);
    FILE *s = fopen((out + "/arcgap_sieve_summary.txt").c_str(), "w");
    fputs(buf, s);
    fclose(s);
    remove(ck_path.c_str());
    if (bmap) { msync(bmap, bmap_len, MS_SYNC); munmap(bmap, bmap_len); }
    return 0;
}
