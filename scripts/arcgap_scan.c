/*
 * arcgap_scan.c -- gap extraction from a PrimeAtlas wheel-30 bitmap (helper of arcgap.py).
 *
 * Byte b of the buffer covers [base + 30 b, base + 30 b + 30); bit j stands for
 * base + 30 b + RESIDUES[j]; a set bit means composite (PrimeAtlas wheel30_layout.py).
 * scan_gaps() walks bytes [b0, b1) and, for the unmarked numbers n with lo <= n < hi, adds
 * every gap between consecutive primes to hist, lists the gaps >= min_gap with their lower
 * prime, tracks the largest gap and the best merit, and carries the last prime across calls.
 * All positions are offsets rel = n - origin (origin = start of the whole search, so
 * 0 <= rel < 2^63), which lets the caller work at any floor below 2^128.
 *
 * Build: gcc -O3 -march=native -shared -fPIC arcgap_scan.c -o arcgap_scan.so -lm
 * License: Apache-2.0
 */
#include <math.h>
#include <stdint.h>

static const int RES[8] = {1, 7, 11, 13, 17, 19, 23, 29};

typedef struct {
    int64_t prev_rel;        /* last prime seen, -1 when none yet */
    int64_t primes;          /* primes found */
    int64_t gaps;            /* gaps counted */
    int64_t n_listed;        /* gaps >= min_gap found (may exceed the output capacity) */
    uint64_t overflow;       /* gaps >= hist_len (not in hist) */
    int64_t max_gap, max_gap_rel;
    double best_merit;
    int64_t best_gap, best_rel;
    int64_t first_rel;       /* first prime seen in this state, -1 when none yet */
} scan_state;

/* byte_rel0: offset of the first number of byte b0; [lo_rel, hi_rel): the window.
 * ln_origin = ln(origin), inv_origin = 1 / origin (doubles) for the merit estimate
 * ln(p1) ~ ln(origin) + rel / origin, used only to pick the best-merit gap.
 * Listed gaps go to out_rel / out_gap from index st->n_listed while below out_cap. */
void scan_gaps(const uint8_t *buf, int64_t b0, int64_t b1, int64_t byte_rel0,
               int64_t lo_rel, int64_t hi_rel, scan_state *st, uint64_t *hist,
               int64_t hist_len, int64_t min_gap, double ln_origin, double inv_origin,
               int64_t *out_rel, int64_t *out_gap, int64_t out_cap) {
    int64_t prev = st->prev_rel;
    for (int64_t b = b0; b < b1; b++) {
        unsigned free_bits = (unsigned)(uint8_t)~buf[b];
        int64_t byte_rel = byte_rel0 + 30 * (b - b0);
        while (free_bits) {
            unsigned j = (unsigned)__builtin_ctz(free_bits);
            free_bits &= free_bits - 1;
            int64_t rel = byte_rel + RES[j];
            if (rel < lo_rel || rel >= hi_rel)
                continue;
            st->primes++;
            if (st->first_rel < 0)
                st->first_rel = rel;
            if (prev >= 0) {
                int64_t g = rel - prev;
                st->gaps++;
                if (g < hist_len)
                    hist[g]++;
                else
                    st->overflow++;
                if (g > st->max_gap) {
                    st->max_gap = g;
                    st->max_gap_rel = prev;
                }
                if ((double)g > st->best_merit * ln_origin) {   /* cheap pre-check */
                    double m = (double)g / (ln_origin + (double)prev * inv_origin);
                    if (m > st->best_merit) {
                        st->best_merit = m;
                        st->best_gap = g;
                        st->best_rel = prev;
                    }
                }
                if (g >= min_gap) {
                    if (st->n_listed < out_cap) {
                        out_rel[st->n_listed] = prev;
                        out_gap[st->n_listed] = g;
                    }
                    st->n_listed++;
                }
            }
            prev = rel;
        }
    }
    st->prev_rel = prev;
}
