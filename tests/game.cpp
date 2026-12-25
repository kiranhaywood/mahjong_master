#include "mahjong/game.hpp"
#include <iostream>
#include <numeric>
using namespace mj;
#define CHECK(x) require((x), #x)
Choices passes{Pass, Pass, Pass, Pass};
Result act(GameState &s, int a) {
    Choices c = passes;
    c[s.actor()] = a;
    return step(s, c);
}
void hand(GameState &s, int p, std::initializer_list<int> h) {
    CHECK(h.size() == 13);
    std::copy(h.begin(), h.end(), s.hands[p]);
    s.waits[p] = invalid;
}
GameState fixture() {
    GameState s{};
    s.wall_metadata = 1025;
    s.extra_tile = 5;
    s.turn(0, AfterDraw);
    s.last_discard_pos = 255;
    s.trigger_tile = empty;
    std::fill_n(s.wall, 84, 1);
    for (int p = 0; p < 4; p++) {
        s.scores[p] = 250;
        hand(s, p, {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 19, 21});
    }
    return s;
}
void audit(const GameState &s) {
    int f[64]{};
    auto take = [&](int x) {
        CHECK(valid(x) && x < 64);
        f[x]++;
    };
    CHECK(s.kans() <= 4 && s.left() >= 0 && s.dora() <= 5 && s.dora() >= s.kans() &&
          s.dora() <= s.kans() + 1);
    for (int i = s.live(); i < 70; i++)
        take(s.wall[i]);
    for (int i = 70 + s.kans(); i < 84; i++)
        take(s.wall[i]);
    int total = s.sticks() * 10;
    for (int p = 0; p < 4; p++) {
        int n = 3 * s.melds(p);
        auto h = s.hands[p];
        for (int j = 0; j < n; j += 3)
            physical(h + j, take);
        for (int j = n; j < 13; j++)
            take(h[j]);
        if (s.waits[p] != invalid)
            CHECK(s.waits[p] == waits(counts(s, p), s.melds(p)));
        total += s.scores[p];
    }
    CHECK(total == 1000);
    if (s.extra_tile != empty)
        take(s.extra_tile);
    int last = -1;
    History history(s);
    for (auto &e : history)
        if (e.kind == Discard) {
            last = e.primary;
            if (!e.claimed)
                take(e.primary);
        }
    if (last >= 0)
        CHECK(last == id(s.history[s.last_discard_pos]));
    for (int i = 0; i < 64; i++)
        CHECK(f[i] == (!valid(i) ? 0 : red(i) ? 1 : suit(i) < 3 && rank(i) == 5 ? 3 : 4));
}
void games() {
    Rng rng(5647);
    int steps = 0;
    for (int i = 0; i < 300; i++) {
        GameState s = start(rng);
        while (s.phase() != EndGame) {
            if (s.phase() == EndHand)
                deal(s, rng);
            Choices moves = passes;
            for (int p = 0; p < 4; p++)
                if ((p == s.actor()) != s.response()) {
                    auto l = legal(s, p);
                    int n = rng() % l.mask.size();
                    l.mask.each([&](int a) {
                        if (!n--)
                            moves[p] = a;
                    });
                    if (l.mask.has(Tsumo))
                        moves[p] = Tsumo;
                    if (l.mask.has(Ron))
                        moves[p] = Ron;
                }
            if (steps % 500 == 0) {
                GameState z = s;
                step(z, moves);
                audit(z);
            }
            step(s, moves);
            audit(s);
            CHECK(++steps < 2000000);
        }
        int sum = 0;
        for (int p = 0; p < 4; p++)
            sum += adjusted(s, p);
        CHECK(!sum);
    }
    std::cout << "300 games, " << steps << " steps\n";
}
void responses() {
    auto s = fixture();
    auto l = legal(s, 0);
    CHECK(l.mask.has(4) && l.mask.has(37) && l.map[4].slot == 4);
    auto z = s;
    act(z, 4);
    CHECK(!History(z).events[0].drawn);
    hand(s, 2, {5, 13, 5, 1, 2, 3, 4, 6, 7, 8, 9, 17, 17});
    act(s, 37);
    CHECK(History(s).events[0].drawn);
    l = legal(s, 2);
    CHECK(l.mask.has(152) && l.mask.has(153) && l.mask.has(154));
    auto open = s;
    step(open, {Pass, 146, 154, Pass});
    CHECK(open.phase() == AfterRinshan && open.dora() == 1 && open.kans() == 1 && open.actor() == 2 &&
          red(open.hands[2][1]));
    act(open, 37);
    CHECK(open.dora() == 2 && open.context_flags == 2);
    auto chi = s;
    step(chi, {Pass, 146, Pass, Pass});
    CHECK(chi.actor() == 1 && chi.phase() == AfterCall && !legal(chi, 1).mask.has(37) &&
          !legal(chi, 1).mask.has(4) && !legal(chi, 1).mask.has(7));
    step(s, {Pass, 146, 152, Pass});
    CHECK(s.actor() == 2 && s.phase() == AfterCall);
    act(s, 0);
    CHECK(!History(s).events[2].drawn);
    s.turn(2, AfterDraw);
    s.extra_tile = 19;
    s.trigger_tile = empty;
    CHECK(legal(s, 2).mask.has(114));
    act(s, 114);
    CHECK(s.phase() == KakanResponse && s.trigger_tile == 13 && s.kans() == 0);
    auto robbed = s;
    hand(robbed, 3, {1, 2, 3, 4, 6, 7, 8, 9, 17, 18, 19, 21, 21});
    robbed.riichi(3, 2);
    auto r = step(robbed, {Pass, Pass, Pass, Ron});
    CHECK(r.robbed && r.scores[3].has(Chankan) && r.scores[3].has(Ippatsu) && !robbed.kans());
    step(s, passes);
    CHECK(s.kans() == 1 && s.dora() == 1 && red(s.hands[2][2]) && (s.hands[2][2] & 64));
    s = fixture();
    hand(s, 0, {13, 5, 5, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4});
    s.wall[70] = 1;
    act(s, 80);
    CHECK(s.closed(0) && s.dora() == 2 && s.kans() == 1 && red(s.hands[0][1]));
    act(s, 76);
    CHECK(s.kans() == 2 && s.dora() == 3 && s.left() == 67);
    s = fixture();
    s.extra_tile = 21;
    act(s, 37);
    for (int p = 1; p < 4; p++)
        CHECK(legal(s, p).mask.has(Ron));
    z = s;
    CHECK(step(z, {Pass, Ron, Ron, Ron}).type == TripleRon && z.honba() == 1);
    z = s;
    z.match(0, 2, 1);
    auto rr = step(z, {Pass, Ron, Ron, Pass});
    CHECK(rr.winners == 6 && rr.delta[1] - rr.delta[2] == 16 && z.sticks() == 0);
    s.riichi(1, 2);
    step(s, passes);
    CHECK((s.furiten_status & 16 * 2) && (s.furiten_status & 4));
    act(s, 37);
    step(s, passes);
    act(s, 37);
    CHECK(!(s.furiten_status & 4) && (s.furiten_status & 32));
}
void rules() {
    auto s = fixture();
    s.extra_tile = 21;
    s.wall_metadata = 1024 + 66;
    CHECK(legal(s, 0).mask.has(75));
    s.wall_metadata++;
    CHECK(!legal(s, 0).mask.has(75));
    s.wall_metadata--;
    act(s, 75);
    CHECK(s.riichi(0) == 1 && s.scores[0] == 250);
    auto z = s;
    step(z, {Pass, Ron, Pass, Pass});
    CHECK(!z.sticks() && !z.riichi(0));
    step(s, passes);
    CHECK(s.riichi(0) == 2 && s.sticks() == 1 && s.scores[0] == 240);
    s = fixture();
    for (int p = 1; p < 4; p++)
        s.riichi(p, 3);
    act(s, 75);
    CHECK(step(s, passes).type == FourReady);
    s = fixture();
    hand(s, 0, {1, 9, 17, 25, 33, 41, 49, 50, 51, 52, 53, 54, 55});
    CHECK(act(s, 145).type == AbortNine);
    s = fixture();
    for (int i = 0; i < 4; i++) {
        s.extra_tile = 49;
        act(s, 37);
        auto r = step(s, passes);
        if (i == 3)
            CHECK(r.type == FourWind);
    }
    s = fixture();
    s.match(7, 1, 0);
    s.scores[3] = 300;
    Result r{Win, 8, 0};
    r.scores[3].base = 2000;
    r.scores[3].liable = 2;
    auto w = settle(s, r);
    CHECK(w.delta[0] == -60 && w.delta[2] == -63 && s.phase() == EndGame);
    s = fixture();
    s.match(7, 0, 0);
    r.winners = 4;
    r.scores[2].base = 240;
    settle(s, r);
    CHECK(s.round() == 8 && s.phase() == EndHand);
    s = fixture();
    s.match(11, 0, 2);
    settle(s, r);
    CHECK(s.phase() == EndGame && s.scores[2] == 280 && !s.sticks());
    s = fixture();
    s.match(7, 0, 0);
    s.scores[2] = 320;
    settle(s, {Exhaustive});
    CHECK(s.phase() == EndHand && s.round() == 7);
    s = fixture();
    append(s, 0, 1);
    append(s, 1, 9);
    auto n = settle(s, {Exhaustive});
    CHECK(n.type == Nagashi && n.winners == 3 && n.delta[0] == 80 && n.delta[1] == 40);
}
void interactions() {
    auto s = fixture();
    // A closed inside wait with no yaku. Passing is forced but still furiten.
    hand(s, 1, {1, 2, 3, 4, 6, 20, 21, 22, 23, 23, 39, 40, 41});
    act(s, 37);
    CHECK((waits(s, 1) & bit(5)) && !legal(s, 1).mask.has(Ron));
    step(s, passes);
    CHECK(s.furiten_status & 2);
    act(s, 37);
    CHECK(!(s.furiten_status & 2));
    s = fixture();
    s.riichi(1, 3);
    append(s, 1, 21);
    append(s, 2, 16);
    CHECK(furiten(s, 1) && History(s).events[0].claimed);
    s = fixture();
    hand(s, 0, {1, 1, 1, 17, 18, 19, 33, 34, 35, 53, 53, 53, 55});
    s.extra_tile = 1;
    s.riichi(0, 3);
    CHECK(legal(s, 0).mask.has(76));
    act(s, 76);
    CHECK(s.closed(0) && s.riichi(0) == 3 && s.dora() == 2);
    s = fixture();
    hand(s, 0, {1, 1, 1, 2, 3, 4, 5, 6, 7, 17, 18, 19, 19});
    s.extra_tile = 1;
    s.riichi(0, 3);
    auto before = waits(s, 0);
    auto reduced = counts(s, 0);
    reduced[0] = 0;
    CHECK(legal(s, 0).mask.has(76) == (waits(reduced, 1) == before));
    s = fixture();
    hand(s, 0, {1, 1, 1, 1, 2, 3, 4, 5, 6, 17, 18, 19, 55});
    s.riichi(0, 3);
    CHECK(!legal(s, 0).mask.has(76));
    s = fixture();
    hand(s, 1, {5, 5, 13, 2, 2, 2, 3, 3, 3, 19, 20, 21, 53});
    s.wall[70] = 2;
    s.wall[71] = 3;
    act(s, 37);
    step(s, {Pass, 154, Pass, Pass});
    CHECK(s.dora() == 1);
    act(s, 77);
    CHECK(s.dora() == 3 && s.kans() == 2 && s.left() == 67);
    act(s, 78);
    CHECK(s.dora() == 4 && s.kans() == 3);
    s.hands[2][0] = 128 | 1;
    s.hands[2][1] = 1;
    s.hands[2][2] = 1;
    s.wall_metadata = uint16_t(1 + (4 << 7) + (5 << 10));
    s.extra_tile = 21;
    act(s, 37);
    auto z = s;
    CHECK(legal(z, 3).mask.has(Ron));
    CHECK(step(z, {Pass, Pass, Pass, Ron}).type == Win);
    CHECK(step(s, passes).type == FourKan);
    s = fixture();
    hand(s, 0, {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 55});
    s.extra_tile = 1;
    s.wall[70] = 2;
    s.wall[71] = 3;
    s.wall[72] = 4;
    s.wall[73] = 53;
    for (int i = 0; i < 4; i++)
        act(s, 76 + i);
    CHECK(s.kans() == 4 && s.left() == 65 && s.dora() == 5);
    legal(s, 0).mask.each([](int a) { CHECK(a < 76 || a >= 144); });
    act(s, 37);
    CHECK(step(s, passes).type == Ongoing);
    s = fixture();
    s.wall_metadata = 1024 + 70;
    act(s, 37);
    for (int i = 1; i < 4; i++)
        legal(s, i).mask.each([](int a) { CHECK(a == Pass || a == Ron); });
    CHECK(s.context_flags == 1 && step(s, passes).type == Exhaustive);
    s = fixture();
    s.match(7, 2, 1);
    s.scores[3] = 300;
    CHECK(settle(s, {Exhaustive}).type == Exhaustive && s.phase() == EndGame && s.scores[3] == 310);
    s = fixture();
    s.match(11, 0, 0);
    settle(s, {AbortNine});
    CHECK(s.phase() == EndHand && s.round() == 11);
    s = fixture();
    s.scores[0] = 0;
    settle(s, {AbortNine});
    CHECK(s.phase() == EndHand);
    s = fixture();
    s.scores[0] = -1;
    settle(s, {AbortNine});
    CHECK(s.phase() == EndGame);
    s = fixture();
    s.turn(1, AfterDraw);
    s.match(0, 2, 1);
    Result r{Win, 2};
    r.scores[1].base = 16000;
    r.scores[1].liable = 2;
    auto a = settle(s, r);
    CHECK(a.delta[2] == -646 && a.delta[1] == 656 && a.delta[3] == 0);
    s = fixture();
    r.loser = 2;
    CHECK(settle(s, r).delta[2] == -640);
    s = fixture();
    r.loser = 3;
    a = settle(s, r);
    CHECK(a.delta[3] == -320 && a.delta[2] == -320);
    s = fixture();
    s.match(11, 0, 2);
    for (auto &w : s.waits)
        w = 0;
    settle(s, {Exhaustive});
    CHECK(s.placement(0) == 1 && s.scores[0] == 270 && s.placement(3) == 4);
    s = fixture();
    s.waits[1] = s.waits[2] = s.waits[3] = 0;
    auto draw = settle(s, {Exhaustive});
    CHECK(draw.delta[0] == 30 && draw.delta[1] == -10 && s.round() == 0);
}
int main() {
    responses();
    rules();
    interactions();
    games();
}
