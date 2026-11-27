/* Checks divq.cuh against native u128 division on random and edge-case inputs. */
#include <cstdio>
#include <random>
#include <stdint.h>
#define DQ_HD
#include "divq.cuh"
int main() {
    std::mt19937_64 rng(7);
    long n = 0, bad = 0;
    auto check = [&](dq_u128 x, uint64_t q) {
        DivQ D = divq_make(q);
        uint64_t r; dq_u128 qq = divq_div(D, x, &r);
        if (qq != x / q || r != (uint64_t)(x % q)) bad++;
        n++;
    };
    const uint64_t edges[] = {1, 2, 3, 7, 30, 0xFFFFFFFFull, 0x100000000ull, (1ull << 63) - 1,
                              1ull << 63, (1ull << 63) + 1, ~0ull, ~0ull - 1};
    for (uint64_t q : edges) for (uint64_t q2 : edges) for (uint64_t q3 : edges) {
        check(((dq_u128)q2 << 64) | q3, q);
        check(((dq_u128)q2 << 64) | q3, q2 | 1);
    }
    for (int i = 0; i < 20000000; i++) {
        int bq = 1 + rng() % 64, bx = 1 + rng() % 128;
        uint64_t q = bq == 64 ? rng() : rng() & ((1ull << bq) - 1);
        if (!q) q = 1;
        dq_u128 x = ((dq_u128)rng() << 64) | rng();
        if (bx < 128) x &= (((dq_u128)1 << bx) - 1);
        check(x, q);
    }
    printf("divisions %ld, mismatches %ld\n", n, bad);
    return bad != 0;
}
