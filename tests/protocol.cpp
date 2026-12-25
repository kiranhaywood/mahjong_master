#include "mahjong/ai/observation.hpp"
#include <array>
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
namespace {
std::array<bool, 157> covered{};
GameState base() {
    GameState s{};
    s.turn(1, AfterDraw);
    s.extra_tile = 17;
    s.trigger_tile = empty;
    s.wall_metadata = 1025;
    s.last_discard_pos = 255;
    for (auto &y : s.wall)
        y = 54;
    for (auto &w : s.waits)
        w = invalid;
    for (auto &v : s.scores)
        v = 250;
    for (auto &h : s.hands)
        std::fill_n(h, 13, Tile(1));
    return s;
}
void check(GameState s, int id, int x = empty) {
    auto l = legal(s, 1);
    if (!l.mask.has(id))
        throw std::runtime_error("missing ID " + std::to_string(id));
    CHECK(!(l.mask.bits[2] >> 29) && l.map[id].x == x);
    ActorInput a;
    encode({s, 1}, a);
    CHECK(a.mask == l.mask && a.indices[id][0] == (x == empty ? 0 : dense(x) + 1));
    int kinds = 0;
    for (int i = 0; i < 12; i++)
        kinds += a.candidate[id][i];
    CHECK(kinds == 1);
    covered[id] = true;
}
void trigger(GameState &s, int x) {
    s.turn(0, DiscardResponse);
    s.extra_tile = empty;
    append(s, 0, x);
    s.trigger_tile = x;
}
} // namespace
int main() {
    for (int q = 0; q < 37; q++) {
        auto s = base();
        auto h = s.hands[1];
        int n = 0;
        for (int t = 0; t < 20 && n < 12; t++)
            if (t != dense(tile(q))) {
                h[n++] = tile(t);
                h[n++] = tile(t);
            }
        h[12] = tile(q);
        s.extra_tile = 52;
        check(s, q, tile(q));
        check(s, q + 38, tile(q));
        check(s, 37, 52);
        check(s, 75, 52);
        s.extra_tile = normal(tile(q));
        check(s, 144, s.extra_tile);
    }
    for (int t = 0; t < 34; t++) {
        auto s = base();
        auto h = s.hands[1];
        int n = 3;
        for (int k = 0; n < 13; k++)
            if (k != t)
                h[n++] = tile(k);
        h[0] = h[1] = h[2] = tile(t);
        if (tile(t) == 54)
            s.wall[74] = 55;
        s.extra_tile = t < 27 && t % 9 == 4 ? tile(34 + t / 9) : tile(t);
        check(s, 76 + t, tile(t));
        h[0] |= 64;
        append(s, 0, tile(t));
        append(s, 1, 16);
        check(s, 110 + t, s.extra_tile);
    }
    for (int i = 0; i < 6; i++) {
        auto s = base();
        auto h = s.hands[1];
        int x = i / 2 == 0 ? 3 : i / 2 == 1 ? 4 : 6;
        Tile c[] = {3, 4, 5, 13, 7, 8, 9, 17, 18, 19, 21, 22, 23};
        std::copy_n(c, 13, h);
        trigger(s, x);
        check(s, 146 + i, x);
        check(s, 156);
    }
    auto s = base();
    Tile pon[] = {5, 5, 13, 7, 8, 9, 17, 18, 19, 21, 22, 23, 24};
    std::copy_n(pon, 13, s.hands[1]);
    trigger(s, 5);
    check(s, 152, 5);
    check(s, 153, 5);
    check(s, 154, 5);
    s = base();
    int i = 0;
    for (int t = 0; t < 34; t++)
        if (edge(t))
            s.hands[1][i++] = tile(t);
    check(s, 145);
    trigger(s, 49);
    check(s, 155, 49);
    CHECK(std::count(covered.begin(), covered.end(), true) == 157);
    std::cout << "all 157 action IDs generated and encoded\n";
}
