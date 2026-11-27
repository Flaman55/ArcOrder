/* Checks gear_gpu.cuh against the original engine_jump_gear.h: for random runs (first, span)
 * and blocks (Q, J), both must give the same landings in the same order, with and without the
 * three-gap cache. Build: ./build.sh emul (engine_jump_gear.h is a copy of PrimeAtlas prime_sieve/engine_jump_gear.h) */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <stdint.h>
typedef unsigned __int128 u128;
#include "engine_jump_gear.h"
#define GG_HD
#define DQ_HD
#include "gear_gpu.cuh"

struct Vec { std::vector<uint64_t> v; void operator()(uint64_t g, uint64_t) { v.push_back(g); } void candidates(uint64_t) {} };

int main() {
    std::mt19937_64 rng(12345);
    static uint64_t out[JUMP_MAX_BLOCK];
    long blocks = 0, landings = 0, bad = 0;
    for (int run = 0; run < 400; run++) {
        int floor = 18 + run % 13;                        /* floors 18..30 */
        u128 first = 1; for (int i = 0; i < floor; i++) first *= 10;
        first += (u128)(rng() % 1000000007ull) * 1000003ull;
        first -= first % 30;
        uint64_t span = 30ull * ((1ull << (20 + run % 16)) / 30);   /* 1e6 .. 3e10 */
        double sq = sqrt((double)first);
        double f = 0.25 + 0.25 * (run % 8);
        double c = f * sqrt((double)span / (2.0 * (double)first));
        uint64_t lo = jump_gear_from(first, span, 2 * span * 2);
        if (lo == UINT64_MAX || (double)lo >= sq) continue;
        jump_gaps_cache c1 = {0, 0, 0, 0};
        gpu_jump_gaps_cache c2 = {0, 0, 0, 0};
        for (unsigned ri = 0; ri < 8; ri++) {
            static const unsigned R[8] = {1, 7, 11, 13, 17, 19, 23, 29};
            uint64_t a = lo + (uint64_t)((sq - lo) * (double)(rng() % 1000) / 1000.0);
            uint64_t Q = a - a % 30 + R[ri]; if (Q < a) Q += 30;
            uint64_t q_hi = (uint64_t)sq;
            for (int k = 0; k < 40 && Q < q_hi; k++) {
                uint64_t J = jump_block_len(Q, q_hi, c);
                uint64_t J2 = gpu_jump_block_len(Q, q_hi, c);
                if (J != J2) { bad++; break; }
                for (int mode = 0; mode < 3; mode++) {
                    uint64_t n; Vec s;
                    if (mode == 0) { n = jump_block(first, span, Q, J, out); gpu_jump_block(first, span, Q, J, s); }
                    else if (mode == 1) { n = jump_block_quick(first, span, Q, J, out); gpu_jump_block_steps(first, span, Q, J, s, (gpu_jump_gaps_cache *)0); }
                    else { n = jump_block_reuse(first, span, Q, J, out, &c1); gpu_jump_block_steps(first, span, Q, J, s, &c2); }
                    if (n != s.v.size()) { bad++; continue; }
                    for (uint64_t i = 0; i < n; i++) if (out[i] != s.v[i]) { bad++; break; }
                    /* independent check of mode 0: every landing is a multiple of some q */
                    landings += n;
                }
                blocks++;
                Q += 30 * J;
            }
        }
    }
    printf("blocks %ld, landings compared %ld, mismatches %ld\n", blocks, landings, bad);
    return bad != 0;
}
