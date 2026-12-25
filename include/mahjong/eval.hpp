#pragma once
#include "state.hpp"
namespace mj {
struct Shape {
    int standard, pairs, orphans;
    int best() const { return std::min({standard, pairs, orphans}); }
};
struct Efficiency {
    Shape shape;
    Mask improving;
    int ukeire;
};
Shape reference(const Counts &, int melds);
Shape shanten(const Counts &, int melds);
Efficiency efficiency(const Counts &, int melds, const Counts &known);
Mask waits(const Counts &, int melds);
inline Mask waits(const GameState &s, int p) {
    return s.waits[p] != invalid ? s.waits[p] : waits(counts(s, p), s.melds(p));
}
inline Mask refresh(GameState &s, int p) {
    return s.waits[p] = waits(s, p);
}
constexpr size_t tableBytes = 10 * (1953125 + 78125);
} // namespace mj
