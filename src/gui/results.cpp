#include "table.hpp"
namespace desk {
namespace {
QString grade(const Score &s) {
    if (s.yakuman)
        return QString("%1× yakuman").arg(s.yakuman);
    if (s.han >= 13)
        return "Counted yakuman";
    if (s.base >= 6000)
        return "Sanbaiman";
    if (s.base >= 4000)
        return "Baiman";
    if (s.base >= 3000)
        return "Haneman";
    if (s.base >= 2000)
        return "Mangan";
    return "Below mangan";
}
QString yaku(const Score &s) {
    static const QStringList names = {
        "Riichi",     "Double riichi", "Ippatsu",    "Menzen tsumo",  "Tanyao",          "Pinfu",
        "Iipeikou",   "Yakuhai",       "Rinshan",    "Chankan",       "Haitei",          "Houtei",
        "Chiitoitsu", "Chanta",        "Ittsu",      "Sanshoku",      "Sanshoku doukou", "Sankantsu",
        "Toitoi",     "Sanankou",      "Shousangen", "Honroutou",     "Ryanpeikou",      "Junchan",
        "Honitsu",    "Chinitsu",      "Tenhou",     "Chiihou",       "Daisangen",       "Suuankou",
        "Tsuuiisou",  "Ryuuiisou",     "Chinroutou", "Kokushi musou", "Daisuushii",      "Shousuushii",
        "Suukantsu",  "Chuuren"};
    QStringList list;
    for (int i = 0; i < names.size(); i++)
        if (s.has(Yaku(i)))
            list << names[i];
    if (s.bonus)
        list << QString("%1 bonus han").arg(s.bonus);
    return list.join(" · ");
}
QString describeHand(const Frame &f, int who) {
    auto &v = f.visible;
    auto tiles = v.hands[who];
    std::vector<int> values(tiles + 3 * v.melds(who), tiles + 13);
    std::sort(values.begin(), values.end(), [](int a, int b) { return normal(a) < normal(b); });
    QStringList names;
    for (int x : values)
        names << tileName(x);
    for (int i = 0; i < v.melds(who); i++) {
        QStringList set;
        physical(tiles + 3 * i, [&](int t) { set << tileName(t); });
        names << "[" + set.join(" ") + "]";
    }
    return names.join(" ") + "  +  <b>" + tileName(f.result.winning) + "</b>";
}
QString signedValue(int x) {
    return (x > 0 ? "+" : QString()) + QString::number(x);
}
} // namespace
QString summary(const Frame &f, const PPO &ppo) {
    auto &v = f.visible;
    auto &r = f.result;
    static const QStringList outcomes = {
        "",           "Win",         "Exhaustive draw", "Nagashi mangan", "Nine terminals",
        "Four winds", "Four riichi", "Triple ron",      "Four kans"};
    QString text = "<h2>" + roundName(f.round) + " &nbsp;·&nbsp; " + outcomes[r.type] + "</h2>";
    if (f.terminal()) {
        text += "<h3>Final standings &nbsp;·&nbsp; " + QString::number(f.totals.hands) +
                " hands</h3><table "
                "cellpadding='5'><tr><th>Place</th><th>Seat</th><th>Score</th><th>Reward</th><th>Wins</"
                "th><th>Deal-ins</th><th>Riichi</th><th>Calls</th><th>Kan</th></tr>";
        for (int rank = 1; rank <= 4; rank++)
            for (int i = 0; i < 4; i++)
                if (v.placement(i) == rank) {
                    text += QString("<tr><td>%1</td><td>%2</td><td><b>%3</b></td><td>%4</td><td>%5</"
                                    "td><td>%6</td><td>%7</td><td>%8</td><td>%9</td></tr>")
                                .arg(rank)
                                .arg(player(i))
                                .arg(100 * v.scores[i])
                                .arg(ppo.rewards[rank - 1])
                                .arg(f.totals.wins[i])
                                .arg(f.totals.dealIns[i])
                                .arg(f.totals.riichi[i])
                                .arg(f.totals.calls[i])
                                .arg(f.totals.kans[i]);
                }
        text += "</table>";
    }
    for (int p = 0; p < 4; p++)
        if ((r.winners >> p) & 1) {
            if (r.type == Nagashi) {
                text += "<p>" + player(p) + " qualifies for nagashi mangan.</p>";
                continue;
            }
            auto &s = r.scores[p];
            text += "<p><b>" + player(p) + (r.loser < 0 ? " · Tsumo" : " · Ron from " + player(r.loser)) +
                    "</b> &nbsp; " + grade(s);
            if (!s.yakuman)
                text += " · " + QString::number(s.han) + " han · " + QString::number(s.fu) + " fu";
            text += " · " + QString::number(s.points(p == f.round % 4, r.loser < 0) * 100) + " points<br>" +
                    describeHand(f, p) + "<br>" + yaku(s);
            if (s.liable >= 0)
                text += " · Liability " + player(s.liable);
            text += "</p>";
        }
    if (r.type == Exhaustive || r.type == Nagashi) {
        QStringList list;
        for (int p = 0; p < 4; p++)
            if ((r.tenpai >> p) & 1)
                list << player(p);
        text += "<p>Tenpai &nbsp; " + (list.isEmpty() ? "None" : list.join(", ")) + "</p>";
    }
    text += "<table cellpadding='4'><tr><th>Seat</th><th>Start</th><th>Riichi "
            "paid</th><th>Settlement</th><th>End</th></tr>";
    int paid = 0;
    for (int p = 0; p < 4; p++) {
        int payment = (v.scores[p] - f.openingScores[p] - r.delta[p]) * 100;
        paid -= payment;
        text += QString("<tr><td>%1</td><td>%2</td><td>%3</td><td>%4</td><td><b>%5</b></td></tr>")
                    .arg(player(p))
                    .arg(100 * f.openingScores[p])
                    .arg(signedValue(payment))
                    .arg(signedValue(100 * r.delta[p]))
                    .arg(100 * v.scores[p]);
    }
    text += "</table>";
    text += QString("<p>Honba %1 → %2 &nbsp; · &nbsp; Deposits %3 + %4 paid → %5 carried</p>")
                .arg(f.honba)
                .arg(v.honba())
                .arg(1000 * f.openingSticks)
                .arg(paid)
                .arg(1000 * v.sticks());
    if (!f.terminal())
        text += v.round() == f.round
                    ? "Dealer continues"
                    : "Dealer rotates to " + player(v.dealer()) + " · " + roundName(v.round());
    else
        text += "<b>Hanchan complete</b>";
    return text;
}
} // namespace desk
