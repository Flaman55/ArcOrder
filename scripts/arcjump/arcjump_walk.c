/* arcjump_walk.c -- jump walk over a wheel-30 bitmap for ArcGap v1 (arcjump.py).
 *
 * The bitmap is engine v7.4's buffer sieved only by the primes below a bound B: byte b, bit j
 * stands for base + 30*b + RES[j]; a set bit means a factor below B was found. Unset bits are
 * survivors. A survivor is tested with a strong probable prime test to base 2 first; one that
 * passes gets the full test: 13 bases 2..41 below MR_DET_BOUND (deterministic,
 * Sorenson-Webster), BPSW above it.
 *
 * Search for gaps >= G (the method of Prime Gap Scout, after Nicely): from a prime p, take
 * the last survivor s <= p + G - 1 and walk down to p. The first prime met becomes the new p
 * (the gap after the old p is < G). If none is met, (p, p + G - 1] has no prime, so the walk
 * goes up from s to the next prime q and the gap q - p >= G is recorded. Survivors already
 * shown composite below the last start are not tested again.
 *
 * Every number inside a recorded gap is proven composite: a set bit is a found factor, a
 * failed test is a compositeness witness. The endpoints are proven prime below MR_DET_BOUND.
 *
 * A slice owns the gaps whose lower prime p lies in slots [own_lo, own_hi). Walks may read up
 * to n_slots; a gap whose upper prime is at or above end_rel is not recorded.
 *
 * License: Apache-2.0
 */
#include <stdint.h>
#include "engine_pt_core.h"

static const int RES[8] = {1, 7, 11, 13, 17, 19, 23, 29};
/* largest j with RES[j] <= r, -1 for r = 0 */
static const int LE[30] = {-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5,
                           5, 5, 5, 6, 6, 6, 6, 6, 6, 7};
static const u128 MR_DET_BOUND = ((u128)179817ULL << 64) | 5885577656943027709ULL;
/* 3317044064679887385961981 = 179817 * 2^64 + 5885577656943027709 */

typedef struct {
    uint64_t tests;       /* survivors tested */
    uint64_t full_tests;  /* survivors that passed base 2 and got the full test */
    uint64_t jumps;       /* primes reached */
    uint64_t endpoint_fail; /* fast mode: a walk prime that failed the full test */
    int64_t n_listed;
    int64_t error;        /* 1: a walk ran off the buffer */
} walk_stats;

static inline int64_t slot_val(int64_t s) { return 30 * (s >> 3) + RES[s & 7]; }

static inline int64_t slot_le(int64_t rel) {   /* last slot with value <= rel, rel >= 1 */
    int64_t b = rel / 30;
    int j = LE[rel % 30];
    return j < 0 ? (b - 1) * 8 + 7 : b * 8 + j;
}

static inline int64_t next_cand(const uint8_t *bm, int64_t s, int64_t n_slots) {
    while (s < n_slots) {
        uint8_t v = bm[s >> 3] >> (s & 7);
        if ((~v) & 1) return s;
        if (v == (0xFF >> (s & 7))) s = (s | 7) + 1; else s++;
    }
    return -1;
}

static inline int64_t prev_cand(const uint8_t *bm, int64_t s, int64_t floor_excl) {
    while (s > floor_excl) {
        if (!((bm[s >> 3] >> (s & 7)) & 1)) return s;
        if ((s & 7) == 7 && bm[s >> 3] == 0xFF) s -= 8; else s--;
    }
    return -1;
}

/* odd n > 41 */
static inline int is_prime_full(u128 n) {
    return n < MR_DET_BOUND ? is_prime_det(n) : is_prime_bpsw(n);
}

/* full = 1: the full test on every survivor that passes base 2; full = 0: base 2 only */
static inline int is_prime_walk(u128 n, walk_stats *st, int full) {
    st->tests++;
    mont m;
    m.n = n;
    u128 x = n;
    for (int i = 0; i < 7; i++) x *= 2 - n * x;
    m.ninv = -x;
    m.one = (-n) % n;
    u128 d = n - 1;
    int s = 0;
    while (!(d & 1)) { d >>= 1; s++; }
    if (!sprp2(&m, d, s)) return 0;
    if (!full) return 1;
    st->full_tests++;
    return is_prime_full(n);
}

int64_t walk_gaps(const uint8_t *bm, int64_t n_slots, uint64_t base_hi, uint64_t base_lo,
                  int64_t own_lo, int64_t own_hi, int64_t end_rel, int64_t min_gap,
                  int64_t *out_p_rel, int64_t *out_gap, int64_t out_cap, int full,
                  walk_stats *st) {
    const u128 base = ((u128)base_hi << 64) | base_lo;
    if (own_hi > n_slots) own_hi = n_slots;
    int64_t p = next_cand(bm, own_lo, n_slots);
    while (p >= 0 && p < own_hi && !is_prime_walk(base + (u128)slot_val(p), st, full))
        p = next_cand(bm, p + 1, n_slots);
    if (p < 0 || p >= own_hi) return 0;
    int64_t known = p;   /* survivors in (p, known] are known composite */
    while (p < own_hi) {
        int64_t vp = slot_val(p);
        int64_t s = slot_le(vp + min_gap - 1);
        if (s >= n_slots) { st->error = 1; return st->n_listed; }
        int64_t floor_excl = known > p ? known : p;
        int64_t t = prev_cand(bm, s, floor_excl);
        int found = 0;
        while (t > floor_excl) {
            if (is_prime_walk(base + (u128)slot_val(t), st, full)) { found = 1; break; }
            t = prev_cand(bm, t - 1, floor_excl);
        }
        if (found) {
            st->jumps++;
            p = t;
            known = s;
            continue;
        }
        /* no prime in (p, p + min_gap - 1]: walk up to the next prime */
        int64_t q = next_cand(bm, s + 1, n_slots);
        for (;;) {
            if (q < 0) { st->error = 1; return st->n_listed; }
            int64_t vq = slot_val(q);
            if (vq >= end_rel) return st->n_listed;
            if (is_prime_walk(base + (u128)vq, st, full)) {
                if (full || is_prime_full(base + (u128)vq)) break;
                st->endpoint_fail++;   /* a base-2 pseudoprime: walk on */
            }
            q = next_cand(bm, q + 1, n_slots);
        }
        if (!full && !is_prime_full(base + (u128)vp)) {
            /* p was a base-2 pseudoprime: the gap below it is unknown; report and go on */
            st->endpoint_fail++;
            st->error = 2;
        }
        if (st->n_listed < out_cap) {
            out_p_rel[st->n_listed] = vp;
            out_gap[st->n_listed] = slot_val(q) - vp;
        }
        st->n_listed++;
        st->jumps++;
        p = q;
        known = q;
    }
    return st->n_listed;
}
