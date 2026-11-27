/* gear_gpu.cuh -- the jump gear of PrimeAtlas engine v7.4 (engine_jump_gear.h) for CUDA.
 *
 * A port of engine_jump_gear.h with the same arithmetic, step for step: every function keeps
 * its name with a gpu_ prefix and runs on host and device. Changes, none touching the
 * arithmetic:
 *   - a landing g of q is handed to a sink (sink(g, q)) instead of being appended to an out
 *     array, so a GPU thread needs no buffer of JUMP_MAX_BLOCK entries;
 *   - the block setup divides by Q with one reciprocal (divq.cuh): the same exact results;
 *   - jump_gear_from() stays host-only (it is in arcgap_gpu.cu's planning code).
 * The proven range and the meaning of every quantity are those of engine_jump_gear.h (see its
 * header and GearProof). test_gear_port.cpp checks that this port and the original give the
 * same landings in the same order.
 *
 * License: Apache-2.0
 */
#ifndef GEAR_GPU_CUH
#define GEAR_GPU_CUH

#include <stdint.h>
#ifndef GG_HD
#define GG_HD __host__ __device__
#endif

#ifndef DQ_HD
#define DQ_HD GG_HD
#endif
#include "divq.cuh"

typedef unsigned __int128 gg_u128;

/* GG_PROFILE: SM cycles of the block setup and of the candidate loop go to sink.prof(setup,
 * loop) (arcgap_gpu's diagnostic build); off, the hooks are empty. */
#if defined(GG_PROFILE) && defined(__CUDA_ARCH__)
#define GG_CLOCK() clock64()
#define GG_PROF(sink, a, b) (sink).prof((a), (b))
#else
#define GG_CLOCK() 0
#define GG_PROF(sink, a, b) ((void)0)
#endif

#define GG_NONE ((gg_u128)0 - 1)
#define GG_MAX_BLOCK 65536u
#define GG_NONE64 UINT64_MAX

/* Smallest x >= 0 with l <= (a x) mod m <= r, 0 <= l <= r < m; GG_NONE if none. */
GG_HD static gg_u128 gpu_jump_first_in(gg_u128 a, gg_u128 m, gg_u128 l, gg_u128 r) {
    if (l == 0) return 0;
    a %= m;
    if (a == 0) return GG_NONE;
    gg_u128 k = (l + a - 1) / a;
    if (a * k <= r) return k;
    gg_u128 y = gpu_jump_first_in(m % a, a, (a - r % a) % a, (a - l % a) % a);
    if (y == GG_NONE) return GG_NONE;
    return (l + m * y + a - 1) / a;
}

/* Smallest x >= 0 with (a x + b) mod 2^64 in [lo, hi], lo <= hi < 2^64; GG_NONE if none. */
GG_HD static gg_u128 gpu_jump_first_range(uint64_t a, uint64_t b, uint64_t lo, uint64_t hi) {
    const gg_u128 m = (gg_u128)1 << 64;
    gg_u128 s = ((gg_u128)lo + m - b) % m, e = s + (hi - lo);
    if (e < m) return gpu_jump_first_in(a, m, s, e);
    gg_u128 x1 = gpu_jump_first_in(a, m, s, m - 1), x2 = gpu_jump_first_in(a, m, 0, e - m);
    return x1 < x2 ? x1 : x2;
}

GG_HD static inline uint64_t gpu_jump_landing(gg_u128 first, uint64_t q, uint64_t k) {
    gg_u128 kq = (gg_u128)k * q;
    while (kq < first) kq += q;
    while (kq - first >= q) kq -= q;
    return (uint64_t)(kq - first);
}

GG_HD static inline uint64_t gpu_jump_block_len(uint64_t Q, uint64_t q_hi, double c) {
    double jd = (double)Q * c / 30.0;
    uint64_t J = jd < 1.0 ? 1 : (jd > GG_MAX_BLOCK ? GG_MAX_BLOCK : (uint64_t)jd);
    if (J > Q / 60) J = Q / 60 ? Q / 60 : 1;
    uint64_t left = (q_hi - Q + 29) / 30;
    return J < left ? J : left;
}

template <class Sink>
GG_HD static void gpu_jump_block_each(gg_u128 first, uint64_t span, uint64_t Q, uint64_t j0,
                                      uint64_t J, Sink &sink) {
    for (uint64_t j = j0; j < J; j++) {
        uint64_t q = Q + 30 * j, r = (uint64_t)(first % q), g = r ? q - r : 0;
        if (g < span) sink(g, q);
    }
}

template <class Sink>
GG_HD static void gpu_jump_block(gg_u128 first, uint64_t span, uint64_t Q, uint64_t J,
                                 Sink &sink) {
    gg_u128 K0 = first / Q, R0 = first - K0 * Q;
    if (K0 >> 62) { gpu_jump_block_each(first, span, Q, 0, J, sink); return; }
    gg_u128 X0 = (K0 << 64) | (uint64_t)((R0 << 64) / Q);
    gg_u128 f30 = (gg_u128)30 * first, a = f30 / Q, r1 = f30 - a * Q;
    gg_u128 S = ((a / Q) << 64) + ((a % Q) << 64) / Q + (r1 << 64) / ((gg_u128)Q * Q);
    uint64_t d_max = 30 * (J - 1);
    double e_ulp = (double)first * (double)d_max * (double)d_max /
                   ((double)Q * (double)Q * (double)Q) * 18446744073709551616.0;
    uint64_t slack = 2 * J + 8;
    double t_d = (double)span / (double)Q * 18446744073709551616.0 + e_ulp * 1.001 +
                 2.0 * slack + 1;
    if (t_d >= 1.8e19) { gpu_jump_block_each(first, span, Q, 0, J, sink); return; }
    uint64_t T = (uint64_t)t_d;
    uint64_t A = (uint64_t)0 - (uint64_t)X0 + slack, B = (uint64_t)S;

    gg_u128 j0 = gpu_jump_first_range(B, A, 0, T - 1);
    if (j0 == GG_NONE || j0 >= J) return;
    gg_u128 ga = gpu_jump_first_range(B, B, 0, T - 1), gc = gpu_jump_first_range(B, B, -T + 1, -1);
    if (ga == GG_NONE || gc == GG_NONE) {
        gpu_jump_block_each(first, span, Q, (uint64_t)j0, J, sink);
        return;
    }
    ga += 1;
    gc += 1;
    uint64_t alpha = B * (uint64_t)ga, beta = (uint64_t)0 - B * (uint64_t)gc;
    uint64_t j = (uint64_t)j0, v = A + B * j;
    for (;;) {
        uint64_t q = Q + 30 * j;
        gg_u128 x = X0 - S * j;
        uint64_t g = gpu_jump_landing(first, q, (uint64_t)(x >> 64) + 1);
        if (g < span) sink(g, q);
        if (v + alpha < T && v + alpha >= v) {
            j += (uint64_t)ga;
            v += alpha;
        } else if (v >= beta) {
            j += (uint64_t)gc;
            v -= beta;
        } else {
            j += (uint64_t)(ga + gc);
            v += alpha - beta;
        }
        if (j >= J) break;
    }
}

GG_HD static uint64_t gpu_jump_first_in64(uint64_t a, uint64_t m, uint64_t l, uint64_t r) {
    if (l == 0) return 0;
    if (a == 0) return GG_NONE64;
    uint64_t k = l / a + (l % a != 0);
    if ((gg_u128)a * k <= r) return k;
    uint64_t y = gpu_jump_first_in64(m % a, a, (a - r % a) % a, (a - l % a) % a);
    if (y == GG_NONE64) return GG_NONE64;
    return (uint64_t)(((gg_u128)l + (gg_u128)m * y + a - 1) / a);
}

GG_HD static uint64_t gpu_jump_first_in_top(uint64_t a, uint64_t l, uint64_t r) {
    if (l == 0) return 0;
    if (a == 0) return GG_NONE64;
    uint64_t k = l / a + (l % a != 0);
    if ((gg_u128)a * k <= r) return k;
    uint64_t y = gpu_jump_first_in64((0 - a) % a, a, (a - r % a) % a, (a - l % a) % a);
    if (y == GG_NONE64) return GG_NONE64;
    gg_u128 x = ((gg_u128)l + ((gg_u128)y << 64) + a - 1) / a;
    return (x >> 64) ? GG_NONE64 : (uint64_t)x;
}

GG_HD static uint64_t gpu_jump_first_range64(uint64_t a, uint64_t b, uint64_t lo, uint64_t hi) {
    uint64_t s = lo - b, width = hi - lo;
    if (s <= UINT64_MAX - width) return gpu_jump_first_in_top(a, s, s + width);
    uint64_t x1 = gpu_jump_first_in_top(a, s, UINT64_MAX), x2 = gpu_jump_first_in_top(a, 0, s + width);
    return x1 < x2 ? x1 : x2;
}

GG_HD static int gpu_jump_gaps(uint64_t B, uint64_t T, uint64_t *ga, uint64_t *gc) {
    if (B == 0) return 0;
    uint64_t qa = 1, da = B, qc = 1, dc = 0 - B;
    while (da >= T || dc >= T) {
        if (da >= dc) {
            uint64_t k = (da - T) / dc + 1, kmax = (da - 1) / dc;
            if (k > kmax) k = kmax;
            if (k == 0) return 0;
            da -= k * dc;
            qa += k * qc;
        } else {
            uint64_t k = (dc - T) / da + 1, kmax = (dc - 1) / da;
            if (k > kmax) k = kmax;
            if (k == 0) return 0;
            dc -= k * da;
            qc += k * qa;
        }
    }
    *ga = qa;
    *gc = qc;
    return 1;
}

GG_HD static inline int gpu_jump_gaps_certified(uint64_t B, uint64_t T, uint64_t ga, uint64_t gc) {
    const gg_u128 M = (gg_u128)1 << 64;
    uint64_t da = B * ga, dc = 0 - B * gc;
    if (da == 0 || da >= T || dc >= T || (gg_u128)da + dc < T) return 0;
    gg_u128 pa = (gg_u128)ga * dc, pc = (gg_u128)gc * da;
    return pa <= M && pc <= M && pa + pc == M;
}

typedef struct {
    uint64_t ga, gc;
    uint64_t kept, walked;
} gpu_jump_gaps_cache;

GG_HD static inline int gpu_jump_gaps_reuse(uint64_t B, uint64_t T, gpu_jump_gaps_cache *cache,
                                            uint64_t *ga, uint64_t *gc) {
    if (cache->ga && gpu_jump_gaps_certified(B, T, cache->ga, cache->gc)) {
        cache->kept++;
        *ga = cache->ga;
        *gc = cache->gc;
        return 1;
    }
    cache->walked++;
    if (!gpu_jump_gaps(B, T, ga, gc)) return 0;
    cache->ga = *ga;
    cache->gc = *gc;
    return 1;
}

/* jump_block_steps() of engine_jump_gear.h (cache = NULL: jump_block_quick()). The block's
 * divisions by Q use one reciprocal of Q (divq.cuh): the same exact quotients and remainders
 * as the original's u128 divisions, X0 and S bit for bit. (r1 2^64) / Q^2 is taken as
 * floor(floor(r1 2^64 / Q) / Q), the same integer. */
template <class Sink>
GG_HD static inline void gpu_jump_block_steps(gg_u128 first, uint64_t span, uint64_t Q,
                                              uint64_t J, Sink &sink,
                                              gpu_jump_gaps_cache *cache) {
    const long long c_start = GG_CLOCK();
    (void)c_start;
    const DivQ D = divq_make(Q);
    uint64_t rem;
    const gg_u128 K0 = divq_div(D, first, &rem);
    const uint64_t R0 = rem;
    if (K0 >> 62) { gpu_jump_block_each(first, span, Q, 0, J, sink); return; }
    const gg_u128 X0 = (K0 << 64) | (uint64_t)divq_div(D, (gg_u128)R0 << 64, &rem);
    const gg_u128 f30 = (gg_u128)30 * first;
    const gg_u128 a = divq_div(D, f30, &rem);
    const uint64_t r1 = rem;
    uint64_t a_mod;
    const gg_u128 a_div = divq_div(D, a, &a_mod);
    const gg_u128 t2 = divq_div(D, (gg_u128)a_mod << 64, &rem);
    const gg_u128 t3 = divq_div(D, divq_div(D, (gg_u128)r1 << 64, &rem), &rem);
    const gg_u128 S = (a_div << 64) + t2 + t3;
    uint64_t d_max = 30 * (J - 1);
    double e_ulp = (double)first * (double)d_max * (double)d_max /
                   ((double)Q * (double)Q * (double)Q) * 18446744073709551616.0;
    uint64_t slack = 2 * J + 8;
    double t_d = (double)span / (double)Q * 18446744073709551616.0 + e_ulp * 1.001 +
                 2.0 * slack + 1;
    if (t_d >= 1.8e19) { gpu_jump_block(first, span, Q, J, sink); return; }
    uint64_t T = (uint64_t)t_d;
    uint64_t A = (uint64_t)0 - (uint64_t)X0 + slack, B = (uint64_t)S;
    uint64_t j = gpu_jump_first_range64(B, A, 0, T - 1), ga, gc;
    if (j == GG_NONE64 || j >= J) return;
    if (!(cache ? gpu_jump_gaps_reuse(B, T, cache, &ga, &gc) : gpu_jump_gaps(B, T, &ga, &gc))) {
        gpu_jump_block(first, span, Q, J, sink);
        return;
    }
    uint64_t alpha = B * ga, beta = (uint64_t)0 - B * gc, v = A + B * j, cand = 0;
    const long long c_loop = GG_CLOCK();
    (void)c_loop;
#ifndef GG_BRANCHY
    /* the same loop without data-dependent branches (default; -DGG_BRANCHY: the original
     * if/else loop, 15% slower at 1e26 on an RTX 5070), so the 32 threads of a warp stay together:
     * the three-gap step by selects; the landing as k q - first modulo 2^64, two corrections
     * each way (the estimate is off by a unit or two), jump_landing()'s loops only if those
     * are not enough */
    const uint64_t f_lo = (uint64_t)first, gac = ga + gc, abeta = alpha - beta;
    for (;;) {
        const uint64_t q = Q + 30 * j;
        const gg_u128 x = X0 - S * j;
        const uint64_t k = (uint64_t)(x >> 64) + 1;
        uint64_t g;
        if (q < ((uint64_t)1 << 58)) {
            int64_t s = (int64_t)(k * q - f_lo);
            s += s < 0 ? (int64_t)q : 0;
            s += s < 0 ? (int64_t)q : 0;
            s -= (uint64_t)s >= q && s >= 0 ? (int64_t)q : 0;
            s -= (uint64_t)s >= q && s >= 0 ? (int64_t)q : 0;
            g = (s >= 0 && (uint64_t)s < q) ? (uint64_t)s : gpu_jump_landing(first, q, k);
        } else {
            g = gpu_jump_landing(first, q, k);
        }
        cand++;
        if (g < span) sink(g, q);
        const bool c1 = v + alpha < T && v + alpha >= v, c2 = v >= beta;
        j += c1 ? ga : (c2 ? gc : gac);
        v += c1 ? alpha : (c2 ? (uint64_t)0 - beta : abeta);
        if (j >= J) break;
    }
#else
    for (;;) {
        uint64_t q = Q + 30 * j;
        gg_u128 x = X0 - S * j;
        uint64_t g = gpu_jump_landing(first, q, (uint64_t)(x >> 64) + 1);
        cand++;
        if (g < span) sink(g, q);
        if (v + alpha < T && v + alpha >= v) {
            j += ga;
            v += alpha;
        } else if (v >= beta) {
            j += gc;
            v -= beta;
        } else {
            j += ga + gc;
            v += alpha - beta;
        }
        if (j >= J) break;
    }
#endif
    sink.candidates(cand);
    GG_PROF(sink, c_loop - c_start, GG_CLOCK() - c_loop);
}

#endif
