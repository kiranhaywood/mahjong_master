#include "mahjong/ai/observation.hpp"
#include <cmath>
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
namespace {
// Exhaustively remove sets without using the distance tables or scoring code.
bool sets(Counts c) {
    int t = 0;
    while (t < 34 && c[t] == 0)
        ++t;
    if (t == 34)
        return true;
    if (c[t] >= 3) {
        auto x = c;
        x[t] -= 3;
        if (sets(x))
            return true;
    }
    if (t < 27 && t % 9 < 7 && c[t + 1] && c[t + 2]) {
        --c[t];
        --c[t + 1];
        --c[t + 2];
        return sets(c);
    }
    return false;
}
bool agari(Counts c, int m) {
    if (!m) {
        if (std::count(c.begin(), c.end(), 2) == 7)
            return true;
        int n = 0;
        for (int t : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33})
            n += c[t] != 0;
        if (n == 13 && std::count(c.begin(), c.end(), 2) == 1)
            return true;
    }
    for (int i = 0; i < 34; i++)
        if (c[i] >= 2) {
            c[i] -= 2;
            if (sets(c))
                return true;
            c[i] += 2;
        }
    return false;
}
Mask bruteWait(Counts c, int m) {
    Mask out = 0;
    for (int t = 0; t < 34; t++)
        if (c[t] < 4) {
            c[t]++;
            if (agari(c, m))
                out |= bit(tile(t));
            c[t]--;
        }
    return out;
}
void generated() {
    Rng rng(90229);
    for (int i = 0; i < 15000; i++) {
        Counts c{};
        int m = i % 5, pair = rng() % 34;
        c[pair] = 2;
        for (int j = m; j < 4;) {
            int t = rng() % 34;
            Counts trial = c;
            if (t < 27 && t % 9 < 7 && rng() % 2)
                for (int k = 0; k < 3; k++)
                    trial[t + k]++;
            else
                trial[t] += 3;
            if (*std::max_element(trial.begin(), trial.end()) > 4)
                continue;
            c = trial;
            ++j;
        }
        int remove;
        do {
            remove = rng() % 34;
        } while (!c[remove]);
        c[remove]--;
        auto ref = bruteWait(c, m);
        CHECK((ref & bit(tile(remove))) && ref == waits(c, m));
    }
}
// Derive known copies from current ownership rather than cumulative channels.
void features() {
    Rng rng(707);
    auto s = start(rng);
    int samples = 0, candidates = 0;
    for (int stepNo = 0; stepNo < 8000; stepNo++) {
        if (s.phase() == EndGame)
            s = start(rng);
        if (s.phase() == EndHand)
            deal(s, rng);
        Choices moves{Pass, Pass, Pass, Pass};
        for (int p = 0; p < 4; p++)
            if (s.response() != (p == s.actor())) {
                auto l = legal(s, p);
                int k = rng() % l.mask.size();
                l.mask.each([&](int a) {
                    if (k-- == 0)
                        moves[p] = a;
                });
                if (stepNo % 13 != 0 || s.response())
                    continue;
                ActorInput a;
                encode({s, p}, a);
                samples++;
                Counts known{}, own{};
                int reds[34]{};
                auto take = [&](Tile x) {
                    known[dense(x)]++;
                    reds[dense(x)] += red(x);
                };
                for (int q = 0; q < 4; q++) {
                    int n = 3 * s.melds(q);
                    for (int j = 0; j < n; j++)
                        take(id(s.hands[q][j]));
                    for (int j = 0; j < n; j += 3)
                        if ((s.hands[q][j] >> 6) > 1)
                            take(normal(s.hands[q][j]));
                    if (q == p)
                        for (int j = n; j < 13; j++) {
                            take(s.hands[p][j]);
                            ++own[dense(s.hands[p][j])];
                        }
                }
                take(s.extra_tile);
                ++own[dense(s.extra_tile)];
                for (auto &e : History(s))
                    if (e.kind == Discard && !e.claimed)
                        take(e.primary);
                for (int j = 0; j < s.dora(); j++)
                    take(s.wall[74 + j]);
                for (int t = 0; t < 34; t++) {
                    for (int n = 0; n < 4; n++) {
                        CHECK(a.x[n][t] == (own[t] > n));
                        CHECK(a.x[5 + n][t] == (known[t] > n));
                    }
                    CHECK(a.x[9][t] == reds[t] && a.x[71][t] * 4 == 4 - known[t]);
                }
                History history(s);
                for (int idx = 0; idx < history.size; idx++) {
                    auto &event = history.events[idx];
                    for (int g = 0; g < 4; g++) {
                        auto &vec = a.history[g][idx];
                        CHECK(vec[(event.player - p + 4) % 4] && vec[4 + event.kind]);
                        CHECK(vec[37] == event.drawn && vec[38] == event.claimed &&
                              vec[43] == idx / 119.f && vec[44]);
                        if (event.primary != empty) {
                            int t = dense(event.primary);
                            CHECK(vec[t >= 27 ? 29 + t - 27 : 20 + t % 9] && vec[36] == red(event.primary));
                        }
                    }
                }
                for (int t = 0; t < 27; ++t)
                    for (int pos = 0; pos < 3; pos++) {
                        int lo = t - pos;
                        bool possible = lo >= 0 && lo / 9 == t / 9 && (lo + 2) / 9 == t / 9;
                        bool blocked = false;
                        if (possible)
                            for (int other = lo; other < lo + 3; ++other)
                                blocked |= other != t && known[other] >= 4;
                        CHECK(a.x[60 + pos][t] == blocked);
                    }
                for (int q = 0; q < 4; q++) {
                    int r = (q + 4 - p) % 4;
                    Mask safe = history.river[q];
                    if (s.riichi(q) >= 2) {
                        for (int j = history.size - 1; j >= 0; --j) {
                            auto &e = history.events[j];
                            if (e.kind == Riichi && e.player == q)
                                break;
                            if (e.kind == Discard)
                                safe |= bit(e.primary);
                        }
                    }
                    for (int t = 0; t < 34; t++) {
                        CHECK(a.x[36 + r][t] == bool(safe & bit(tile(t))));
                        CHECK(a.x[52 + r][t] == (t < 27 && t % 9 >= 3 && bool(safe & bit(tile(t - 3)))));
                        CHECK(a.x[56 + r][t] == (t < 27 && t % 9 < 6 && bool(safe & bit(tile(t + 3)))));
                    }
                    if (r)
                        l.mask.each([&](int action) {
                            if (action <= ReadyDraw)
                                CHECK(a.candidate[action][19 + r] == bool(safe & bit(l.map[action].x)));
                        });
                    CHECK(a.match[r] == s.scores[q] / 250.f);
                    CHECK(a.match[95 + 4 * r + q] == 1);
                }
                int choice = moves[p];
                if (choice > ReadyDraw)
                    continue;
                auto after = s;
                step(after, moves);
                auto hand = counts(after, p);
                int m = after.melds(p);
                auto d = reference(hand, m).best();
                int u = 0;
                for (int t = 0; t < 34; t++)
                    if (known[t] < 4) {
                        hand[t]++;
                        if (reference(hand, m).best() < d)
                            u += 4 - known[t];
                        hand[t]--;
                    }
                auto &row = a.candidate[choice];
                CHECK(row[16] * 8 == d && std::abs(row[18] * 136 - u) < 1e-4 && row[17] && row[19]);
                CHECK(waits(after, p) == bruteWait(hand, m));
                candidates++;
            }
        step(s, moves);
    }
    CHECK(candidates > 200);
    std::cout << "checked " << samples << " projections and " << candidates << " real discards\n";
}
void rules() {
    Rng rng(256);
    auto s = start(rng);
    auto fill = [](GameState &z, int p, std::initializer_list<int> tiles) {
        CHECK(tiles.size() == 13);
        std::copy(tiles.begin(), tiles.end(), z.hands[p]);
        z.waits[p] = invalid;
    };
    // Disjoint sets across seats. All three opponents wait on West.
    fill(s, 0, {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 55});
    fill(s, 1, {17, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 51});
    fill(s, 2, {33, 33, 33, 34, 34, 34, 35, 35, 35, 36, 36, 36, 51});
    fill(s, 3, {6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 51});
    s.extra_tile = 51;
    for (int p = 1; p < 4; p++) {
        s.riichi(p, 3);
        s.scores[p] -= 10;
    }
    s.match(0, 0, 3);
    step(s, {ReadyDraw, 0, 0, 0});
    auto a = s;
    auto r = step(a, {0, Ron, Ron, Ron});
    CHECK(r.type == TripleRon && a.sticks() == 3 && a.scores[0] == 250 && a.honba() == 1);
    auto b = s;
    CHECK(step(b, {0, Pass, Pass, Pass}).type == FourReady && b.sticks() == 4 && b.scores[0] == 240);
    auto c = s;
    CHECK(step(c, {0, Pass, Ron, Pass}).type == Win && c.sticks() == 0 && c.riichi(0) == 0);
    // Three in an exposed pon plus the fourth concealed can have a formal fifth wait.
    auto f = start(rng);
    fill(f, 0, {65, 1, 1, 17, 18, 19, 33, 34, 35, 53, 53, 53, 1});
    CHECK(waits(f, 0) == bit(1));
    Counts known{};
    known[0] = 4;
    CHECK(!efficiency(counts(f, 0), 1, known).ukeire);
    // A prior concealed kan and two later visible sets of dragons.
    auto z = start(rng);
    fill(z, 0, {53 | 192, 53, 53, 54 | 64, 54 | 64, 54, 55 | 64, 55 | 128, 55, 1, 2, 3, 49});
    z.turn(1, DiscardResponse);
    auto v = score(z, 0, 49, false);
    CHECK(v.has(Daisangen) && v.liable == 2 && v.base == 8000);
    // Two qualifying rivers replace the exhaustive transfers. Dealer rotates if not ready.
    auto g = start(rng);
    g.match(10, 1, 1);
    g.scores[0] -= 10;
    for (auto &w : g.waits)
        w = 0;
    append(g, 0, 1);
    append(g, 1, 55);
    append(g, 2, 2);
    append(g, 3, 7);
    auto result = settle(g, {Exhaustive});
    CHECK(result.type == Nagashi && result.winners == 3 && result.delta[0] == 60 && result.delta[1] == 70);
    CHECK(g.phase() == EndGame && g.sticks() == 0 && g.placement(1) == 1);
    // Deliberately malformed added kan: the one red was already in the pon.
    auto bad = start(rng);
    append(bad, 0, 5);
    append(bad, 1, 26);
    append(bad, 1, 30, 13);
    bool rejected = false;
    try {
        History h(bad);
    } catch (...) {
        rejected = true;
    }
    CHECK(rejected);
}
} // namespace
int main() {
    generated();
    features();
    rules();
}
