/* divq.cuh -- exact division by a 64-bit divisor with a precomputed reciprocal (Moller and
 * Granlund, "Improved division by invariant integers", IEEE Trans. Computers 60 (2011)),
 * for host and device.
 *
 * A GPU has no hardware division: a u128 / u64 in CUDA is a software routine. The jump gear's
 * block setup divides several numbers by the same Q, so one reciprocal per block turns each
 * of those divisions into a few multiplications and at most two corrections. The results are
 * the exact quotients and remainders (test_divq.cpp checks them against u128 division).
 *
 * License: Apache-2.0
 */
#ifndef DIVQ_CUH
#define DIVQ_CUH

#include <stdint.h>

#ifndef DQ_HD
#define DQ_HD __host__ __device__
#endif

typedef unsigned __int128 dq_u128;

DQ_HD static inline int dq_clz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll((long long)x);
#else
    return __builtin_clzll(x);
#endif
}

DQ_HD static inline uint64_t dq_mulhi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (uint64_t)(((dq_u128)a * b) >> 64);
#endif
}

/* v = floor((2^128 - 1) / d) - 2^64 for normalized d (top bit set): Algorithm 2 of the paper
 * (an 11-bit start refined by Newton steps, multiplications only). */
DQ_HD static inline uint64_t dq_reciprocal(uint64_t d) {
    const uint64_t d0 = d & 1, d9 = d >> 55, d40 = (d >> 24) + 1, d63 = (d >> 1) + d0;
    const uint64_t v0 = ((1ull << 19) - 3 * (1ull << 8)) / d9;             /* d9 in [256, 512) */
    const uint64_t v1 = (v0 << 11) - ((v0 * v0 * d40) >> 40) - 1;
    const uint64_t v2 = (v1 << 13) + ((v1 * ((1ull << 60) - v1 * d40)) >> 47);
    const uint64_t e = ((v2 >> 1) & (0 - d0)) - v2 * d63;
    const uint64_t v3 = (dq_mulhi(v2, e) >> 1) + (v2 << 31);
    const dq_u128 t = (dq_u128)v3 * d + d;
    return v3 - (uint64_t)(t >> 64) - d;
}

/* Divisor Q with its normalization shift and reciprocal. */
struct DivQ {
    uint64_t q, dn, v;
    int s;
};

DQ_HD static inline DivQ divq_make(uint64_t q) {
    DivQ D;
    D.q = q;
    D.s = dq_clz64(q);
    D.dn = q << D.s;
    D.v = dq_reciprocal(D.dn);
    return D;
}

/* (u1 u0) / dn for u1 < dn, dn normalized: Algorithm 4 of the paper. */
DQ_HD static inline uint64_t dq_step(uint64_t u1, uint64_t u0, uint64_t dn, uint64_t v,
                                     uint64_t *r) {
    dq_u128 qq = (dq_u128)v * u1 + (((dq_u128)u1 << 64) | u0);
    uint64_t q1 = (uint64_t)(qq >> 64) + 1, q0 = (uint64_t)qq;
    uint64_t rr = u0 - q1 * dn;
    if (rr > q0) { q1--; rr += dn; }
    if (rr >= dn) { q1++; rr -= dn; }
    *r = rr;
    return q1;
}

/* n / Q and n % Q for any u128 n. */
DQ_HD static inline dq_u128 divq_div(const DivQ &D, dq_u128 n, uint64_t *rem) {
    const int s = D.s;
    const uint64_t n1 = (uint64_t)(n >> 64), n0 = (uint64_t)n;
    /* n << s as three words (n2 n1s n0s) */
    const uint64_t n2 = s ? n1 >> (64 - s) : 0;
    const uint64_t n1s = s ? (n1 << s) | (n0 >> (64 - s)) : n1;
    const uint64_t n0s = n0 << s;
    uint64_t r;
    const uint64_t qh = dq_step(n2, n1s, D.dn, D.v, &r);
    const uint64_t ql = dq_step(r, n0s, D.dn, D.v, &r);
    *rem = r >> s;
    return ((dq_u128)qh << 64) | ql;
}

#endif
