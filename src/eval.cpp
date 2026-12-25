#include "mahjong/eval.hpp"
#include <vector>
namespace mj {
namespace {
// Independent rank DP. State tracks two pending runs across this rank,
// remaining groups and whether the head is still required.
struct Reference {
    const Counts &c;
    int8_t cache[34][5][5][5][2]{};
    int rec(int t, int a, int b, int need, int head) {
        if (t == 34)
            return need || head || a || b ? 50 : 0;
        auto &v = cache[t][a][b][need][head];
        if (v)
            return v - 1;
        int result = 50;
        for (int pair = 0; pair <= head; pair++)
            for (int trip = 0; trip <= std::min(1, need); trip++) {
                int base = a + b + pair * 2 + 3 * trip;
                int limit = t < 27 && t % 9 < 7 ? need - trip : 0;
                for (int run = 0; run <= limit && base + run <= 4; run++) {
                    int missing = std::max(0, base + run - c[t]);
                    result = std::min(result, missing + rec(t + 1, b, run, need - trip - run, head - pair));
                }
            }
        v = result + 1;
        return result;
    }
};
struct Specials {
    int distinct = 0, pairs = 0, term = 0, termPairs = 0;
    explicit Specials(const Counts &c) {
        for (int t = 0; t < 34; t++) {
            distinct += c[t] > 0;
            pairs += c[t] >= 2;
            if (edge(t)) {
                term += c[t] > 0;
                termPairs += c[t] >= 2;
            }
        }
    }
    Shape make(int standard, int melds) const {
        if (melds)
            return {standard, 99, 99};
        return {standard, 6 - pairs + std::max(0, 7 - distinct), 13 - term - (termPairs > 0)};
    }
};
constexpr int power[] = {1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125};
// Entry 2*m+h is the minimum additions to form m melds and h pairs.
// Multi-source directed distance transform from every feasible target.
using Row = std::array<uint8_t, 10>;
struct Table {
    int n;
    std::vector<Row> data;
    void targets(int key, int start, int m, int h) {
        data[key][2 * m + h] = 0;
        if (m == 4)
            return;
        for (int k = start; k < 2 * n; k++) {
            int i = k / 2;
            if (!(k & 1)) {
                if (key / power[i] % 5 < 2)
                    targets(key + 3 * power[i], k + 1, m + 1, h);
            } else if (n == 9 && i <= 6 && key / power[i] % 5 < 4 && key / power[i + 1] % 5 < 4 &&
                       key / power[i + 2] % 5 < 4) {
                targets(key + 31 * power[i], k, m + 1, h);
            }
        }
    }
    explicit Table(int length) : n(length), data(power[n]) {
        for (auto &r : data)
            r.fill(32);
        targets(0, 0, 0, 0);
        for (int i = 0; i < n; i++)
            targets(2 * power[i], 0, 0, 1);
        for (int d = 1; d < power[n]; d *= 5) {
            for (int z = 0; z < power[n]; z += d * 5)
                for (int i = z; i < z + d; i++) {
                    for (int j = i + 3 * d; j >= i; j -= d)
                        for (int k = 0; k < 10; k++)
                            data[j][k] = std::min<int>(data[j][k], 1 + data[j + d][k]);
                    for (int j = i + d; j < i + 5 * d; j += d)
                        for (int k = 0; k < 10; k++)
                            data[j][k] = std::min(data[j][k], data[j - d][k]);
                }
        }
    }
};
Row combine(const Row &a, const Row &b) {
    Row out;
    out.fill(32);
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10 - i; j++) {
            if (!(i & j & 1))
                out[i + j] = std::min<int>(out[i + j], a[i] + b[j]);
        }
    return out;
}
int finish(const Row &a, const Row &b, int m) {
    int best = 32;
    for (int i = 0; i <= 9 - 2 * m; i++)
        best = std::min(best, a[i] + b[9 - 2 * m - i]);
    return best - 1;
}
struct Lookup {
    const Row *r[4];
    Row lo, hi;
    explicit Lookup(const Counts &c) {
        static const Table suits(9), honors(7);
        for (int g = 0; g < 4; g++) {
            int k = 0;
            for (int i = 0; i < (g == 3 ? 7 : 9); i++) {
                int v = c[9 * g + i];
                require(unsigned(v) <= 4, "concealed multiplicity");
                k += v * power[i];
            }
            r[g] = &(g == 3 ? honors : suits).data[k];
        }
        lo = combine(*r[0], *r[1]);
        hi = combine(*r[2], *r[3]);
    }
};
} // namespace
Shape reference(const Counts &c, int m) {
    Reference solver{c};
    require(unsigned(m) <= 4, "invalid meld count");
    Shape answer{solver.rec(0, 0, 0, 4 - m, 1) - 1, 99, 99};
    if (m)
        return answer;
    // Independent distance to targets. Choose seven distinct pairs
    // maximizing the number of already present tiles.
    auto copies = c;
    std::partial_sort(copies.begin(), copies.begin() + 7, copies.end(), std::greater<int>{});
    answer.pairs = 13;
    for (int i = 0; i < 7; ++i)
        answer.pairs -= std::min(2, copies[i]);
    constexpr int terminals[] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    for (int pair : terminals) {
        int missing = 0;
        for (int t : terminals)
            missing += std::max(0, 1 + (pair == t) - c[t]);
        answer.orphans = std::min(answer.orphans, missing - 1);
    }
    return answer;
}
Shape shanten(const Counts &c, int m) {
    require(unsigned(m) <= 4, "invalid meld count");
    Lookup l(c);
    return Specials(c).make(finish(l.lo, l.hi, m), m);
}
static Efficiency analyze(const Counts &c, int m, const Counts *known) {
    require(unsigned(m) <= 4, "invalid meld count");
    Lookup l(c);
    Specials base(c);
    Efficiency e{base.make(finish(l.lo, l.hi, m), m), 0, 0};
    int best = e.shape.best();
    if (!known && best != 0)
        return e;
    for (int g = 0; g < 4; g++) {
        Row complement = combine(g < 2 ? l.hi : l.lo, *l.r[g ^ 1]);
        for (int j = 0; j < (g == 3 ? 7 : 9); j++) {
            int t = 9 * g + j;
            if (c[t] == 4)
                continue;
            Specials next = base;
            next.distinct += c[t] == 0;
            next.pairs += c[t] == 1;
            if (edge(t)) {
                next.term += c[t] == 0;
                next.termPairs += c[t] == 1;
            }
            if (next.make(finish(complement, l.r[g][power[j]], m), m).best() < best) {
                e.improving |= bit(tile(t));
                if (known)
                    e.ukeire += 4 - (*known)[t];
            }
        }
    }
    return e;
}
Efficiency efficiency(const Counts &c, int m, const Counts &known) {
    return analyze(c, m, &known);
}
Mask waits(const Counts &c, int m) {
    return analyze(c, m, nullptr).improving;
}
} // namespace mj
