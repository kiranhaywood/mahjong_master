#pragma once
#include "eval.hpp"
namespace mj {
enum Yaku {
    RiichiY,
    DoubleRiichi,
    Ippatsu,
    MenzenTsumo,
    Tanyao,
    Pinfu,
    Iipeikou,
    Yakuhai,
    Rinshan,
    Chankan,
    Haitei,
    Houtei,
    Chiitoi,
    Chanta,
    Ittsu,
    Sanshoku,
    SanshokuDoukou,
    Sankantsu,
    Toitoi,
    Sanankou,
    Shousangen,
    Honroutou,
    Ryanpeikou,
    Junchan,
    Honitsu,
    Chinitsu,
    Tenhou,
    Chiihou,
    Daisangen,
    Suuankou,
    Tsuuiisou,
    Ryuuiisou,
    Chinroutou,
    Kokushi,
    Daisuushii,
    Shousuushii,
    Suukantsu,
    Chuuren
};
struct Score {
    Mask yaku = 0;
    int han = 0, fu = 0, bonus = 0, yakuman = 0, base = 0, liable = -1;
    bool has(Yaku y) const { return (yaku >> y) & 1; }
    void add(Yaku y, int n = 1) {
        yaku |= 1ULL << y;
        if (y >= Tenhou)
            yakuman++;
        else
            han += n;
    }
    int points(bool dealer, bool tsumo) const {
        if (!tsumo)
            return ((dealer ? 6 : 4) * base + 99) / 100;
        return (1 + 2 * dealer) * ((base * 2 + 99) / 100) + (dealer ? 0 : 2 * ((base + 99) / 100));
    }
};
int basePoints(int han, int fu, int limit = 0);
Score score(const GameState &, int p, Tile winning, bool tsumo, bool includeUra = true);
} // namespace mj
