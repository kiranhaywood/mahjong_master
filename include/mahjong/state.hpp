#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace mj {
using Tile = uint8_t;
using Mask = uint64_t;
using Counts = std::array<int, 34>;
using Rng = std::mt19937_64;
constexpr Tile empty = 63;
constexpr Mask invalid = 1ULL << 63;
inline void require(bool b, const char *what) {
    if (!b)
        throw std::runtime_error(what);
}
constexpr int id(int x) {
    return x & 63;
}
constexpr int suit(int x) {
    return (x >> 4) & 3;
}
constexpr int rank(int x) {
    return x & 15;
}
constexpr bool red(int x) {
    return suit(x) < 3 && rank(x) == 13;
}
constexpr int normal(int x) {
    return id(x) - (red(x) ? 8 : 0);
}
constexpr bool valid(int x) {
    return rank(x) >= 1 && (rank(x) <= (suit(x) == 3 ? 7 : 9) || red(x));
}
constexpr int dense(int x) {
    return 9 * suit(x) + rank(normal(x)) - 1;
}
constexpr int identity(int x) {
    return red(x) ? 34 + suit(x) : dense(x);
}
constexpr Tile tile(int t) {
    return Tile(t >= 34 ? 16 * (t - 34) + 13 : 16 * (t / 9) + t % 9 + 1);
}
constexpr Mask bit(int x) {
    return 1ULL << normal(x);
}
constexpr bool edge(int t) {
    return t >= 27 || t % 9 == 0 || t % 9 == 8;
}
constexpr bool green(int t) {
    return t == 19 || t == 20 || t == 21 || t == 23 || t == 25 || t == 32;
}
constexpr int successor(int t) {
    return t == 30 ? 27 : t == 33 ? 31 : t < 27 && t % 9 == 8 ? t - 8 : t + 1;
}
constexpr int rel(int p, int self) {
    return (p + 4 - self) & 3;
}
enum Phase {
    StartHand,
    Draw,
    AfterDraw,
    AfterRinshan,
    AfterCall,
    DiscardResponse,
    KakanResponse,
    EndHand,
    EndGame
};
struct GameState {
    Mask waits[4];
    int16_t scores[4];
    uint16_t match_metadata, wall_metadata;
    Tile turn_metadata, riichi_status, furiten_status, extra_tile;
    Tile wall[84], hands[4][13], history[120], tsumogiri[11];
    Tile history_pos, discard_count, last_discard_pos, trigger_tile, context_flags;
    int round() const { return match_metadata & 15; }
    int dealer() const { return round() & 3; }
    int honba() const { return (match_metadata >> 4) & 63; }
    int sticks() const { return match_metadata >> 10; }
    void match(unsigned r, unsigned h, unsigned s) {
        require(r < 12 && h < 64 && s < 64, "match field overflow");
        match_metadata = uint16_t(r | (h << 4) | (s << 10));
    }
    int live() const { return wall_metadata & 127; }
    int kans() const { return (wall_metadata >> 7) & 7; }
    int dora() const { return (wall_metadata >> 10) & 7; }
    int left() const { return 70 - kans() - live(); }
    int actor() const { return turn_metadata & 3; }
    Phase phase() const { return Phase(turn_metadata >> 2); }
    bool response() const { return phase() == DiscardResponse || phase() == KakanResponse; }
    bool fresh() const { return phase() == AfterDraw || phase() == AfterRinshan; }
    void turn(int p, Phase f) {
        require(unsigned(p) < 4 && f <= EndGame, "turn");
        turn_metadata = Tile(p | (f << 2));
    }
    int riichi(int p) const { return (riichi_status >> (p * 2)) & 3; }
    void riichi(int p, int n) {
        require(unsigned(p) < 4 && unsigned(n) < 4, "riichi");
        riichi_status = (riichi_status & ~(3 << (2 * p))) | (n << (2 * p));
    }
    int melds(int p) const {
        int m = 0;
        while (m < 4 && hands[p][3 * m] >= 64)
            ++m;
        return m;
    }
    bool closed(int p) const {
        for (int i = 0; i < melds(p); i++)
            if (hands[p][3 * i] >> 6 != 3)
                return false;
        return true;
    }
    int placement(int p) const {
        int n = 1;
        for (int j = 0; j < 4; j++)
            n += scores[j] > scores[p] || (j < p && scores[j] == scores[p]);
        return n;
    }
    int wind(int p) const { return 27 + rel(p, dealer()); }
    int value(int p, int t) const { return (t >= 31) + (t == wind(p)) + (t == 27 + round() / 4); }
};
static_assert(sizeof(GameState) == 320 && std::is_trivially_copyable_v<GameState> &&
              std::is_standard_layout_v<GameState>);
static_assert(offsetof(GameState, waits) == 0 && offsetof(GameState, scores) == 32 &&
              offsetof(GameState, match_metadata) == 40 && offsetof(GameState, wall_metadata) == 42);
static_assert(offsetof(GameState, turn_metadata) == 44 && offsetof(GameState, extra_tile) == 47 &&
              offsetof(GameState, wall) == 48 && offsetof(GameState, hands) == 132);
static_assert(offsetof(GameState, history) == 184 && offsetof(GameState, tsumogiri) == 304 &&
              offsetof(GameState, history_pos) == 315 && offsetof(GameState, context_flags) == 319);
enum EventKind { Discard, Chi, Pon, Daiminkan, Ankan, Kakan, Riichi, Dora };
constexpr int chiCode[6] = {0, 12, 10, 14, 11, 15};
struct Event {
    EventKind kind;
    int player;
    int primary = empty, source = -1, position = 0;
    bool supplied = false, drawn = false, claimed = false;
};
struct History {
    Event events[120];
    int size = 0;
    Mask river[4]{};
    bool interrupted = false, first[4]{true, true, true, true}, dbl[4]{};
    explicit History(const GameState &);
    const Event *begin() const { return events; }
    const Event *end() const { return events + size; }
};
void append(GameState &, int player, int code, int payload = empty, bool drawn = false);
void deal(GameState &, Rng &);
GameState start(Rng &);
void draw(GameState &, int);
Counts counts(const GameState &, int, bool extra = false);
template <class F> void physical(const Tile *m, F f) {
    for (int j = 0; j < 3; j++)
        f(id(m[j]));
    if (m[0] >> 6 >= 2)
        f(normal(m[0]));
}
} // namespace mj
