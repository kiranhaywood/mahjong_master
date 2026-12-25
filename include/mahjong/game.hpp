#pragma once
#include "score.hpp"
namespace mj {
constexpr int numActions = 157;
enum ActionId {
    DiscardDraw = 37,
    Ready = 38,
    ReadyDraw = 75,
    ConcealedKan = 76,
    AddedKan = 110,
    Tsumo = 144,
    Nine = 145,
    Chii = 146,
    Pung = 152,
    OpenKan = 154,
    Ron = 155,
    Pass = 156
};
struct PolicyMask {
    Mask bits[3]{};
    bool has(int a) const { return unsigned(a) < numActions && (bits[a / 64] >> (a % 64) & 1); }
    int size() const { return std::popcount(bits[0]) + std::popcount(bits[1]) + std::popcount(bits[2]); }
    bool operator==(const PolicyMask &) const = default;
    template <class F> void each(F f) const {
        for (int g = 0; g < 3; g++)
            for (Mask b = bits[g]; b; b &= b - 1)
                f(g * 64 + std::countr_zero(b));
    }
};
static_assert(sizeof(PolicyMask) == 24);
struct Action {
    Tile x = empty, slot = 255, a = empty, b = empty;
};
struct Legal {
    PolicyMask mask;
    Action map[numActions];
    void add(int i, Action a = {}) {
        require(unsigned(i) < numActions && !mask.has(i), "duplicate or invalid action");
        mask.bits[i / 64] |= 1ULL << (i % 64);
        map[i] = a;
    }
    const Action &get(int i) const {
        require(mask.has(i), "illegal action");
        return map[i];
    }
};
enum Outcome { Ongoing, Win, Exhaustive, Nagashi, AbortNine, FourWind, FourReady, TripleRon, FourKan };
struct Result {
    Outcome type = Ongoing;
    int winners = 0, loser = -1, tenpai = 0;
    Tile winning = empty;
    bool robbed = false;
    Score scores[4]{};
    int delta[4]{};
};
using Choices = std::array<int, 4>;
Legal legal(const GameState &, int);
bool furiten(const GameState &, int);
void makeMeld(GameState &, int, int, Action);
Result step(GameState &, const Choices &);
Result settle(GameState &, Result);
int adjusted(const GameState &, int);
} // namespace mj
