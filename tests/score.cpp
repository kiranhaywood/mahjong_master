#include "mahjong/score.hpp"
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
GameState hand(const char *digits) {
    GameState s{};
    s.wall_metadata = 1025;
    s.wall[74] = 55;
    s.turn(2, DiscardResponse);
    int n = 0, g = 0;
    for (; *digits; digits++)
        if (*digits == ' ')
            g++;
        else
            s.hands[1][n++] = 16 * g + *digits - '0';
    CHECK(n == 13);
    s.extra_tile = empty;
    return s;
}
int main() {
    auto win = [](const char *d, int x) { return score(hand(d), 1, x, false); };
    auto a = win("12345 45677 789", 6);
    CHECK(a.has(Pinfu) && a.fu == 30 && a.points(false, false) == 10);
    CHECK(win("12346 45677 789", 5).base == 0);
    CHECK(win("1122 3344 5566 7", 55).fu == 25);
    CHECK(win("19 19 19 1234567", 1).has(Kokushi));
    CHECK(win("1112345678999", 5).has(Chuuren));
    CHECK(win("111222 333 444 5", 53).has(Suuankou));
    CHECK(win("111222 333 44 55", 36).has(Sanankou));
    CHECK(win("123 123 123 5557", 55).has(Sanshoku));
    CHECK(win("123456789 11 22", 34).has(Ittsu));
    CHECK(win("1122334455667", 7).has(Ryanpeikou));
    CHECK(win("111999 11199 99", 41).has(Chinroutou));
    CHECK(win("   1112223334445", 53).yakuman == 3);
    CHECK(win("  2223334446668", 40).has(Ryuuiisou));
    CHECK(win("123 456 789 1122", 49).has(Yakuhai));
    CHECK(basePoints(4, 30) == 1920 && basePoints(3, 60) == 1920 && basePoints(5, 30) == 2000 &&
          basePoints(13, 25) == 8000);
    auto s = hand("123 456 789 1122");
    s.turn(1, AfterRinshan);
    CHECK(score(s, 1, 49, true).has(Rinshan));
    CHECK(win("234 456 345 6662", 50).has(Yakuhai));
    CHECK(win("234 456 3456677", 38).has(Tanyao));
    CHECK(win("112233 456 789 1", 49).has(Iipeikou));
    CHECK(win("123 789 123 1115", 53).has(Chanta));
    CHECK(win("123 789 1239991", 33).has(Junchan));
    auto triples = win("222 222 22 55577", 34);
    CHECK(triples.has(SanshokuDoukou) && triples.has(Toitoi) && triples.has(Sanankou));
    CHECK(win("123 456  5556667", 55).has(Shousangen));
    CHECK(win("1199 1199 1199 1", 49).has(Honroutou));
    CHECK(win("123456789  1 555", 33).has(Ittsu));
    CHECK(win("123456789   5551", 49).has(Honitsu));
    CHECK(win("1122334455667", 7).has(Chinitsu));
    CHECK(win("123   5556667771", 49).has(Daisangen));
    CHECK(win("123   1112223334", 52).has(Shousuushii));
    auto honors = win("   1112223334445", 53);
    CHECK(honors.has(Daisuushii) && honors.has(Tsuuiisou));
    auto first = hand("12345 45677 789");
    first.turn(1, AfterDraw);
    CHECK(score(first, 1, 6, true).has(Chiihou));
    first.match(1, 0, 0);
    CHECK(score(first, 1, 6, true).has(Tenhou));
    first.match(0, 0, 0);
    append(first, 1, 31);
    append(first, 1, 1);
    first.riichi(1, 2);
    first.wall_metadata = 1024 + 70;
    first.wall[79] = 4;
    auto a1 = score(first, 1, 6, true), a2 = score(first, 1, 6, true, false);
    CHECK(a1.has(DoubleRiichi) && a1.has(MenzenTsumo) && a1.has(Ippatsu) && a1.has(Haitei) && a1.fu == 20);
    CHECK(a1.bonus == a2.bonus + 1);
    first.turn(1, AfterRinshan);
    auto rin = score(first, 1, 6, true);
    CHECK(rin.has(Rinshan) && !rin.has(Haitei));
    auto last = hand("12346 45677 789");
    last.context_flags = 1;
    CHECK(score(last, 1, 5, false).has(Houtei));
    last.context_flags = 2;
    CHECK(!score(last, 1, 5, false).base);
    last.turn(2, KakanResponse);
    CHECK(score(last, 1, 5, false).has(Chankan));
    last.turn(2, DiscardResponse);
    last.riichi(1, 3);
    CHECK(score(last, 1, 5, false).has(RiichiY));
    auto kans = hand("111222333 456 7");
    for (int j = 0; j < 3; j++)
        kans.hands[1][3 * j] |= 128;
    auto scored = score(kans, 1, 39, false);
    CHECK(scored.has(Sankantsu) && scored.fu == 60);
    kans.hands[1][9] = 128 | 17;
    kans.hands[1][10] = kans.hands[1][11] = 17;
    CHECK(score(kans, 1, 39, false).has(Suukantsu));
    auto pao = hand("   5556667771112");
    for (int j = 0; j < 3; j++)
        pao.hands[1][3 * j] |= 64;
    pao.hands[1][7] |= 128;
    auto value = score(pao, 1, 50, false);
    CHECK(value.liable == 2 && value.yakuman == 2);
    auto doubleWind = hand("123 456 789 1155");
    doubleWind.match(1, 0, 0);
    doubleWind.hands[1][0] |= 64;
    auto fu = score(doubleWind, 1, 53, false);
    CHECK(fu.fu == 30 && fu.has(Yakuhai));
    // A four-fu pair crosses the 30fu boundary here. A two-fu pair would not.
    auto wind = hand("222 222 22246 11");
    wind.match(1, 0, 0);
    for (int i = 0; i < 9; i += 3)
        wind.hands[1][i] |= 64;
    auto triplets = score(wind, 1, 37, false);
    CHECK(triplets.has(SanshokuDoukou) && triplets.fu == 40);
    CHECK(basePoints(6, 30) == 3000 && basePoints(8, 30) == 4000 && basePoints(11, 30) == 6000);
    CHECK(a.points(true, false) == 15 && a.points(false, true) == 11 && a.points(true, true) == 15);
}
