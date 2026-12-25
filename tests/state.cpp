#include "mahjong/state.hpp"
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
template <class F> void rejects(F f) {
    try {
        f();
    } catch (std::runtime_error &) {
        return;
    }
    CHECK(false);
}
int main() {
    std::cout << "GameState " << sizeof(GameState) << " alignment " << alignof(GameState) << " offsets "
              << offsetof(GameState, wall) << ' ' << offsetof(GameState, hands) << ' '
              << offsetof(GameState, history) << ' ' << offsetof(GameState, context_flags) << '\n';
    int n = 0;
    for (int i = 0; i < 64; i++) {
        if (valid(i)) {
            ++n;
            CHECK(tile(identity(i)) == i && tile(dense(i)) == normal(i));
        }
        for (int c : chiCode)
            CHECK(!valid(c));
    }
    CHECK(n == 37 && successor(8) == 0 && successor(30) == 27 && successor(33) == 31);
    Rng rng(71);
    auto s = start(rng);
    CHECK(s.left() == 69 && s.extra_tile == s.wall[0] && s.dora() == 1);
    int freq[64]{};
    for (auto x : s.wall)
        ++freq[x];
    for (auto &h : s.hands)
        for (auto x : h)
            ++freq[x];
    for (int i = 0; i < 64; i++)
        CHECK(freq[i] == (!valid(i) ? 0 : red(i) ? 1 : suit(i) < 3 && rank(i) == 5 ? 3 : 4));
    s.match(11, 63, 63);
    CHECK(s.round() == 11 && s.honba() == 63 && s.sticks() == 63);
    rejects([&] { s.match(12, 0, 0); });
    rejects([&] { s.match(0, 64, 0); });
    rejects([&] { s.match(0, 0, 64); });
    for (int i = 0; i < 6; i++) {
        append(s, 0, i / 2 == 2 ? 6 : 4, empty, i & 1);
        append(s, 1, chiCode[i]);
    }
    append(s, 1, 5);
    append(s, 2, 26);
    append(s, 2, 30, 5);
    append(s, 2, 28, 17);
    append(s, 3, 31);
    append(s, 3, 13);
    append(s, 0, 27);
    s.wall_metadata += 1024;
    append(s, 0, 32);
    History h(s);
    CHECK(h.size == 20 && h.events[14].source == 1 && h.events[15].primary == 17 &&
          h.events[19].primary == s.wall[75]);
    for (int i = 0; i < 6; i++)
        CHECK(h.events[2 * i].claimed && h.events[2 * i].drawn == bool(i & 1) &&
              h.events[2 * i + 1].position == i / 2 && h.events[2 * i + 1].supplied == bool(i & 1));
    rejects([&] { append(s, 0, 60); });
    s.history_pos = 119;
    rejects([&] { append(s, 0, 30, 5); });
    for (int i = 33; i < 64; i++)
        if (!valid(i)) {
            GameState bad{};
            rejects([&] { append(bad, 0, i); });
            bad.history_pos = 1;
            bad.history[0] = i;
            rejects([&] { History log(bad); });
        }
    GameState max{};
    for (int i = 0; i < 86; i++)
        append(max, i % 4, 1, empty, i % 2);
    rejects([&] { append(max, 1, 2); });
    while (max.history_pos < 120)
        append(max, 0, 31);
    CHECK(History(max).size == 120);
    rejects([&] { append(max, 1, 31); });
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            max.riichi(i, j);
            CHECK(max.riichi(i) == j);
        }
    max.wall_metadata = 1024 + 70;
    rejects([&] { draw(max, 0); });
}
