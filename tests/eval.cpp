#include "mahjong/eval.hpp"
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
int main() {
    Rng rng(47);
    for (int i = 0; i < 30000; i++) {
        int m = i % 5;
        Counts c{};
        for (int j = 0; j < 13 - 3 * m; j++) {
            int t;
            do {
                t = rng() % 34;
            } while (c[t] == 4);
            c[t]++;
        }
        auto e = efficiency(c, m, c);
        auto ref = reference(c, m);
        CHECK(ref.pairs == e.shape.pairs && ref.orphans == e.shape.orphans &&
              ref.standard == e.shape.standard && ref.best() == e.shape.best());
        Mask w = 0, imp = 0;
        int u = 0;
        for (int t = 0; t < 34; t++)
            if (c[t] < 4) {
                c[t]++;
                auto v = i < 1200 ? reference(c, m) : shanten(c, m);
                c[t]--;
                if (v.best() < ref.best()) {
                    imp |= bit(tile(t));
                    u += 4 - c[t];
                }
                if (v.best() == -1)
                    w |= bit(tile(t));
            }
        CHECK(w == waits(c, m) && imp == e.improving && u == e.ukeire);
    }
    Counts k{};
    for (int t = 0; t < 34; t++)
        if (edge(t))
            k[t]++;
    CHECK(std::popcount(waits(k, 0)) == 13);
    Counts seven{2, 2, 2, 2, 2, 2, 1};
    CHECK(shanten(seven, 0).pairs == 0);
    Counts four{4};
    CHECK(!(waits(four, 3) & bit(1)));
    Counts single{1}, known{4};
    CHECK(waits(single, 4) == bit(1) && efficiency(single, 4, known).ukeire == 0);
    std::cout << "table bytes " << tableBytes << '\n';
}
