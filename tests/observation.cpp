#include "mahjong/ai/observation.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
void compare(GameState s, int p) {
    ActorInput a, b;
    Privileged v, w;
    encode({s, p}, a);
    privileged(s, p, v);
    CHECK(a.length == History(s).size);
    for (int t = 0; t < 34; t++) {
        int k = 0;
        for (int i = 5; i <= 8; i++)
            k += a.x[i][t];
        CHECK(k + 4 * a.x[71][t] == 4);
    }
    for (int i = a.length; i < 120; i++)
        for (auto &g : a.history)
            for (float f : g[i])
                CHECK(!f);
    for (float f : a.match)
        CHECK(std::isfinite(f) && std::abs(f) < 10);
    for (int j = 0; j < 4; j++)
        if (j != p) {
            s.furiten_status ^= 17 << j;
            s.waits[j] = invalid;
            for (int i = 3 * s.melds(j); i < 13; i++)
                s.hands[j][i] = tile((i + 5) % 34);
        }
    for (int i = 0; i < 84; i++)
        if (i < 74 || i >= 74 + s.dora())
            s.wall[i] = 9;
    if (s.actor() != p && s.extra_tile != empty)
        s.extra_tile = 9;
    std::reverse(s.hands[p] + 3 * s.melds(p), s.hands[p] + 13);
    encode({s, p}, b);
    privileged(s, p, w);
    CHECK(!std::memcmp(&a, &b, sizeof(a)));
    CHECK(std::memcmp(&v, &w, sizeof(v)));
}
int main() {
    Rng rng(771);
    auto s = start(rng);
    ActorInput a;
    encode({s, 0}, a);
    CHECK(!a.length && a.match[0] == 1 && a.match[7] == 1 && a.match[123] == 1 &&
          a.x[12][dense(s.extra_tile)]);
    CHECK(a.candidate[37][15] && a.indices[37][0] == dense(s.extra_tile) + 1);
    int phases = 0, n = 0;
    for (int it = 0; it < 48000; it++) {
        if (s.phase() == EndGame)
            s = start(rng);
        if (s.phase() == EndHand)
            deal(s, rng);
        Choices choices{};
        for (int p = 0; p < 4; p++)
            if ((p == s.actor()) != s.response()) {
                auto m = legal(s, p).mask;
                if (m.size() > 1 || it % 50 == 0 || s.phase() == KakanResponse ||
                    s.phase() == AfterRinshan) {
                    compare(s, p);
                    phases |= 1 << s.phase();
                    n++;
                }
                int k = rng() % m.size();
                m.each([&](int a) {
                    if (k-- == 0)
                        choices[p] = a;
                });
                m.each([&](int a) {
                    if ((a >= 76 && a < 144) || a == 154)
                        choices[p] = a;
                });
            }
        step(s, choices);
    }
    std::cout << "phase bits " << phases << " hidden perturbations " << n << '\n';
    CHECK(phases == 124);
    // Public defensive timing and a claimed river use the same log.
    GameState golden{};
    golden.wall_metadata = 2049;
    golden.wall[74] = golden.wall[75] = 4;
    golden.riichi(2, 3);
    golden.turn(3, DiscardResponse);
    golden.extra_tile = empty;
    golden.trigger_tile = 6;
    golden.match(9, 2, 1);
    for (int j = 0; j < 4; j++) {
        golden.waits[j] = invalid;
        golden.scores[j] = 250;
    }
    Tile tiles[] = {1, 1, 1, 1, 2, 3, 13, 7, 9, 17, 22, 23, 24};
    std::copy_n(tiles, 13, golden.hands[0]);
    append(golden, 2, 31);
    append(golden, 2, 9);
    append(golden, 1, 32);
    append(golden, 3, 18);
    append(golden, 1, 16);
    append(golden, 1, 3);
    append(golden, 3, 6);
    auto h = golden.hands[1];
    h[0] = 18 | 64;
    h[1] = 18 | 192;
    h[2] = 18;
    encode({golden, 0}, a);
    CHECK(a.x[10][4] == .4f && a.x[4][4] && a.x[11][3] == .4f);
    CHECK(a.x[38][8] && a.x[38][2] && !a.x[38][5] && a.x[54][5]);
    CHECK(a.x[61][1] && a.x[76][10] == .25f && a.x[71][10] == .25f);
    CHECK(a.history[1][3][38] && a.history[1][4][12 + 3] && a.history[1][4][16]);
    CHECK(a.match[41] && a.match[43] && a.match[46] == 69 / 70.f && a.match[47] == 2 / 63.f);
    CHECK(a.x[40][28] == 0 && a.x[40][30] == .5f && a.x[40][29] == .5f);
    // A structurally winning response sees only the face-up dora.
    golden = {};
    golden.wall_metadata = 1025;
    golden.wall[74] = 33;
    golden.wall[79] = 4;
    golden.riichi(0, 3);
    golden.turn(1, DiscardResponse);
    golden.extra_tile = empty;
    golden.trigger_tile = 6;
    golden.waits[0] = invalid;
    Tile waiting[] = {1, 2, 3, 4, 5, 20, 21, 22, 23, 23, 39, 40, 41};
    std::copy_n(waiting, 13, golden.hands[0]);
    append(golden, 1, 6);
    encode({golden, 0}, a);
    CHECK(a.mask.has(Ron) && a.candidate[Ron][28]);
    auto visible = a.candidate[Ron][27];
    golden.wall[79] = 51;
    encode({golden, 0}, a);
    CHECK(a.candidate[Ron][27] == visible && a.x[69][5]);
}
