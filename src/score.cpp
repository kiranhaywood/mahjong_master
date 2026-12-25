#include "mahjong/score.hpp"
namespace mj {
int basePoints(int h, int f, int limit) {
    if (limit)
        return limit * 8000;
    if (h >= 13)
        return 8000;
    if (h >= 11)
        return 6000;
    if (h >= 8)
        return 4000;
    if (h >= 6)
        return 3000;
    return h >= 5 ? 2000 : std::min(2000, f << (h + 2));
}
namespace {
struct Group {
    int t;
    bool seq, open, kan;
};
struct Solver {
    const GameState &s;
    int p, win, m;
    bool tsumo, closed;
    Counts c, total{};
    Group groups[4]{};
    Score common{}, best{};
    int bonus = 0, liability = -1;
    Solver(const GameState &state, int player, Tile x, bool self, bool ura)
        : s(state), p(player), win(dense(x)), m(s.melds(p)), tsumo(self), closed(s.closed(p)),
          c(counts(s, p)) {
        c[win]++;
        total = c;
        bonus = red(x);
        for (int i = 3 * m; i < 13; i++)
            bonus += red(s.hands[p][i]);
        int dragons = 0, winds = 0;
        for (int i = 0; i < m; i++) {
            auto a = s.hands[p] + i * 3;
            physical(a, [&](int y) {
                total[dense(y)]++;
                bonus += red(y);
            });
            int t = dense(a[0]);
            bool seq = t != dense(a[1]);
            groups[i] = {seq ? std::min(t, dense(a[1])) : t, seq, (a[0] >> 6) != 3, (a[0] >> 6) >= 2};
            if (((t >= 31 && ++dragons == 3) || (t >= 27 && t < 31 && ++winds == 4)) && groups[i].open)
                liability = a[1] >> 6;
        }
        for (int i = 0; i < s.dora(); i++) {
            bonus += total[successor(dense(s.wall[74 + i]))];
            if (ura && s.riichi(p) >= 2)
                bonus += total[successor(dense(s.wall[79 + i]))];
        }
        int suits = 0;
        bool honor = false, allEdge = true, allSimple = true, allGreen = true;
        for (int t = 0; t < 34; t++)
            if (total[t]) {
                if (t >= 27)
                    honor = true;
                else
                    suits |= 1 << (t / 9);
                allEdge &= edge(t);
                allSimple &= !edge(t);
                allGreen &= green(t);
            }
        if (!suits)
            common.add(Tsuuiisou);
        if (allGreen)
            common.add(Ryuuiisou);
        if (allEdge) {
            if (!honor)
                common.add(Chinroutou);
            else
                common.add(Honroutou, 2);
        }
        if (allSimple)
            common.add(Tanyao);
        if (std::popcount(unsigned(suits)) == 1) {
            if (honor)
                common.add(Honitsu, 2 + closed);
            else {
                common.add(Chinitsu, 5 + closed);
                int b = 9 * std::countr_zero(unsigned(suits));
                bool gates = !m && c[b] >= 3 && c[b + 8] >= 3;
                for (int j = b + 1; j < b + 8; j++)
                    gates &= c[j] > 0;
                if (gates)
                    common.add(Chuuren);
            }
        }
        History h(s);
        if (s.riichi(p) >= 2) {
            if (h.dbl[p])
                common.add(DoubleRiichi, 2);
            else
                common.add(RiichiY);
            if (s.riichi(p) == 2)
                common.add(Ippatsu);
        }
        if (tsumo) {
            if (closed)
                common.add(MenzenTsumo);
            if (h.first[p] && s.phase() == AfterDraw)
                common.add(p == s.dealer() ? Tenhou : Chiihou);
            if (s.phase() == AfterRinshan)
                common.add(Rinshan);
            else if (s.phase() == AfterDraw && !s.left())
                common.add(Haitei);
        } else if (s.phase() == KakanResponse)
            common.add(Chankan);
        else if (s.context_flags & 1)
            common.add(Houtei);
    }
    void offer(Score a) {
        if (!a.han && !a.yakuman)
            return;
        if (a.yakuman) {
            a.han = a.fu = 0;
            a.yaku &= ~((1ULL << Tenhou) - 1);
            if (a.has(Daisangen) || a.has(Daisuushii))
                a.liable = liability;
        } else {
            a.bonus = bonus;
            a.han += bonus;
        }
        a.base = basePoints(a.han, a.fu, a.yakuman);
        if (a.base > best.base || (a.base == best.base && a.han > best.han))
            best = a;
    }
    void evaluate(int head, int completed) {
        Score a = common;
        int seq[27]{}, trip[34]{}, runs = 0, concealed = 0, kans = 0;
        bool outside = edge(head), honor = head >= 27;
        int wait = completed < 0 ? 2 : 0;
        int fu = 20 + 2 * s.value(p, head);
        for (int i = 0; i < 4; i++) {
            auto [t, run, open, kan] = groups[i];
            if (run) {
                seq[t]++;
                runs++;
                outside &= t % 9 == 0 || t % 9 == 6;
                if (i == completed &&
                    (win == t + 1 || (win == t + 2 && t % 9 == 0) || (win == t && t % 9 == 6)))
                    wait = 2;
            } else {
                open |= i == completed && !tsumo;
                trip[t]++;
                concealed += !open;
                kans += kan;
                fu += (open ? 2 : 4) * (edge(t) ? 2 : 1) * (kan ? 4 : 1);
                outside &= edge(t);
                honor |= t >= 27;
                int n = s.value(p, t);
                if (n)
                    a.add(Yakuhai, n);
            }
        }
        if (runs == 4 && !wait && fu == 20 && closed)
            a.add(Pinfu);
        if (closed) {
            int same = 0;
            for (int n : seq)
                same += n / 2;
            if (same == 2)
                a.add(Ryanpeikou, 3);
            else if (same)
                a.add(Iipeikou);
        }
        for (int i = 0; i < 9; i++) {
            if (seq[i] && seq[i + 9] && seq[i + 18])
                a.add(Sanshoku, 1 + closed);
            if (trip[i] && trip[i + 9] && trip[i + 18])
                a.add(SanshokuDoukou, 2);
            if (i % 3 == 0 && seq[i * 3] && seq[i * 3 + 3] && seq[i * 3 + 6])
                a.add(Ittsu, 1 + closed);
        }
        if (!runs)
            a.add(Toitoi, 2);
        if (runs && outside) {
            if (honor)
                a.add(Chanta, 1 + closed);
            else
                a.add(Junchan, 2 + closed);
        }
        if (concealed == 4)
            a.add(Suuankou);
        else if (concealed == 3)
            a.add(Sanankou, 2);
        if (kans == 4)
            a.add(Suukantsu);
        else if (kans == 3)
            a.add(Sankantsu, 2);
        int dr = trip[31] + trip[32] + trip[33], wi = trip[27] + trip[28] + trip[29] + trip[30];
        if (dr == 3)
            a.add(Daisangen);
        else if (dr == 2 && head >= 31)
            a.add(Shousangen, 2);
        if (wi == 4)
            a.add(Daisuushii);
        else if (wi == 3 && head >= 27 && head < 31)
            a.add(Shousuushii);
        fu += wait + (tsumo ? (a.has(Pinfu) ? 0 : 2) : (closed ? 10 : 0));
        if (fu == 20 && !closed)
            fu = 30;
        a.fu = ((fu + 9) / 10) * 10;
        offer(a);
    }
    void partition(int n, int head) {
        int t = 0;
        while (t < 34 && !c[t])
            ++t;
        if (n == 4) {
            if (t != 34)
                return;
            if (head == win)
                evaluate(head, -1);
            for (int i = m; i < 4; i++)
                if (groups[i].t == win || (groups[i].seq && win > groups[i].t && win <= groups[i].t + 2))
                    evaluate(head, i);
            return;
        }
        if (t == 34)
            return;
        if (c[t] >= 3) {
            c[t] -= 3;
            groups[n] = {t, false, false, false};
            partition(n + 1, head);
            c[t] += 3;
        }
        if (t < 27 && t % 9 < 7 && c[t + 1] && c[t + 2]) {
            c[t]--;
            c[t + 1]--;
            c[t + 2]--;
            groups[n] = {t, true, false, false};
            partition(n + 1, head);
            c[t]++;
            c[t + 1]++;
            c[t + 2]++;
        }
    }
    Score solve() {
        if (!m) {
            if (std::count(c.begin(), c.end(), 2) == 7) {
                Score a = common;
                a.add(Chiitoi, 2);
                a.fu = 25;
                offer(a);
            }
            int n = 0;
            for (int i = 0; i < 34; i++)
                n += edge(i) && c[i] > 0;
            if (n == 13 && common.has(Honroutou)) {
                Score a = common;
                a.add(Kokushi);
                offer(a);
            }
        }
        for (int i = 0; i < 34; i++)
            if (c[i] >= 2) {
                c[i] -= 2;
                partition(m, i);
                c[i] += 2;
            }
        return best;
    }
};
} // namespace
Score score(const GameState &s, int p, Tile x, bool self, bool ura) {
    require(valid(x), "winning tile");
    return Solver(s, p, x, self, ura).solve();
}
} // namespace mj
