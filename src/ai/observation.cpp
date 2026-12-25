#include "mahjong/ai/observation.hpp"
#include <cstring>
namespace mj {
ObservableView::ObservableView(const GameState &s, int p) : self(p), actions(legal(s, p)) {
    auto &v = visible;
    std::copy_n(s.scores, 4, v.scores);
    v.match_metadata = s.match_metadata;
    v.wall_metadata = s.wall_metadata;
    v.turn_metadata = s.turn_metadata;
    v.riichi_status = s.riichi_status;
    v.furiten_status = s.furiten_status & (17 << p);
    v.extra_tile = s.actor() == p ? s.extra_tile : empty;
    std::copy_n(s.wall + 74, s.dora(), v.wall + 74);
    for (int j = 0; j < 4; j++) {
        std::copy_n(s.hands[j], j == p ? 13 : 3 * s.melds(j), v.hands[j]);
        v.waits[j] = j == p ? s.waits[p] : invalid;
    }
    std::copy_n(s.history, s.history_pos, v.history);
    std::copy_n(s.tsumogiri, (s.discard_count + 7) / 8, v.tsumogiri);
    v.history_pos = s.history_pos;
    v.discard_count = s.discard_count;
    v.last_discard_pos = s.last_discard_pos;
    v.trigger_tile = s.trigger_tile;
    v.context_flags = s.context_flags;
}
namespace {
struct Encoder {
    const ObservableView &view;
    ActorInput &out;
    const GameState &s = view.visible;
    int p = view.self;
    bool own = p == s.actor();
    History log{s};
    Counts known{}, dora{}, c = counts(s, p, own);
    Mask safe[4]{};
    int last[4][2]{{empty, empty}, {empty, empty}, {empty, empty}, {empty, empty}};
    Shape shape{99, 99, 99};
    Efficiency current{};
    int bonus = 0, secured = 0;
    int value(int x) const { return dora[dense(x)] + red(x); }
    void see(int x) {
        ++known[dense(x)];
        if (red(x))
            out.x[9][dense(x)] = 1;
    }
    void publicEvents() {
        bool accepted[4]{};
        int i = 0;
        auto &x = out.x;
        for (auto &e : log) {
            int j = rel(e.player, p), t = e.primary == empty ? -1 : dense(e.primary);
            if (e.kind == Riichi && s.riichi(e.player) >= 2)
                accepted[j] = true;
            if (e.kind == Discard) {
                if (!e.claimed)
                    see(e.primary);
                x[24 + j][t] += .25f;
                x[28 + j][t] += red(e.primary);
                x[32 + j][t] += .25f * e.drawn;
                x[73 + j][t] += .25f * e.claimed;
                last[j][1] = last[j][0];
                last[j][0] = e.primary;
                safe[j] |= bit(e.primary);
                // The latest unresolved discard is still a ron opportunity.
                if (s.phase() != DiscardResponse || i + 1 < log.size)
                    for (int k = 0; k < 4; k++)
                        if (accepted[k])
                            safe[k] |= bit(e.primary);
            }
            for (int g = 0; g < 4; g++) {
                auto &h = out.history[g][i];
                h[j] = h[4 + e.kind] = 1;
                if (e.source >= 0)
                    h[12 + rel(e.source, p)] = h[16] = 1;
                if (t >= 0) {
                    h[17 + (t / 9 == g ? 0 : t < 27 ? 1 : 2)] = 1;
                    h[t < 27 ? 20 + t % 9 : 29 + t - 27] = 1;
                    h[36] = red(e.primary);
                    h[45] = t / 9 == 2;
                    h[46] = green(t);
                    h[47] = 1;
                }
                h[37] = e.drawn;
                h[38] = e.claimed;
                if (e.kind == Chi)
                    h[39 + e.position] = 1;
                h[42] = e.supplied;
                h[43] = i / 119.f;
                h[44] = 1;
            }
            ++i;
        }
        out.length = i;
    }
    void tiles() {
        auto &x = out.x;
        for (int i = 0; i < s.dora(); i++) {
            int y = s.wall[74 + i];
            see(y);
            dora[successor(dense(y))]++;
            x[11][dense(y)] += .2f;
        }
        if (s.phase() == KakanResponse)
            see(s.trigger_tile);
        for (int j = 0; j < 4; j++) {
            int a = (p + j) & 3;
            for (int i = 0; i < 3 * s.melds(a); i += 3) {
                auto m = s.hands[a] + i;
                if (!j && dense(m[0]) == dense(m[1]))
                    secured += s.value(p, dense(m[0]));
                physical(m, [&](int y) {
                    int t = dense(y);
                    see(y);
                    x[16 + j][t] += .25f;
                    x[20 + j][t] += red(y);
                    if (m[0] >> 6 == 3)
                        x[77 + j][t] += .25f;
                    if (!j)
                        bonus += value(y);
                });
            }
            for (int i = 0; i < 2; i++)
                if (last[j][i] != empty) {
                    int t = dense(last[j][i]);
                    x[44 + 4 * i + j][t] = 1;
                    x[81 + 4 * i + j][t] = red(last[j][i]);
                }
        }
        for (int i = 3 * s.melds(p); i < 13 + own; i++) {
            int y = i == 13 ? s.extra_tile : s.hands[p][i];
            see(y);
            bonus += value(y);
            if (red(y))
                x[4][dense(y)] = 1;
        }
        if (s.fresh()) {
            x[12][dense(s.extra_tile)] = 1;
            x[13][dense(s.extra_tile)] = red(s.extra_tile);
        }
        if (s.response()) {
            x[14][dense(s.trigger_tile)] = 1;
            x[15][dense(s.trigger_tile)] = red(s.trigger_tile);
        }
        if (!own) {
            current = efficiency(c, s.melds(p), known);
            shape = current.shape;
        } else {
            auto full = shanten(c, s.melds(p));
            if (full.standard == -1)
                shape.standard = -1;
            if (full.pairs == -1)
                shape.pairs = -1;
            if (full.orphans == -1)
                shape.orphans = -1;
        }
        for (int t = 0; t < 34; t++) {
            require(known[t] <= 4, "observable tile multiplicity");
            for (int k = 0; k < 4; k++) {
                x[k][t] = c[t] > k;
                x[5 + k][t] = known[t] > k;
            }
            x[10][t] = dora[t] / 5.f;
            for (int j = 0; j < 4; j++) {
                x[36 + j][t] = bool(safe[j] & bit(tile(t)));
                x[40 + j][t] = s.value((p + j) & 3, t) / 2.f;
                if (t < 27) {
                    x[52 + j][t] = t % 9 >= 3 && (safe[j] & bit(tile(t - 3)));
                    x[56 + j][t] = t % 9 < 6 && (safe[j] & bit(tile(t + 3)));
                }
            }
            if (t < 27) {
                for (int k = 0; k < 3; k++)
                    if (t % 9 >= k && t % 9 - k <= 6)
                        for (int u = t - k; u <= t - k + 2; u++)
                            if (u != t && known[u] == 4)
                                x[60 + k][t] = 1;
                x[63][t] = (t % 9 + 1) / 9.f;
                x[64][t] = edge(t);
            } else
                x[89 + t - 27][t] = 1;
            x[65][t] = t >= 27;
            x[66][t] = green(t);
            x[67][t] = t >= 27 && t < 31;
            x[68][t] = t >= 31;
            x[70][t] = !own && (current.improving & bit(tile(t)));
            x[69][t] = x[70][t] && shape.best() == 0;
            x[71][t] = (4 - known[t]) * .25f;
            x[72][t] = t < 27 && t % 9 == 4 && !x[9][t];
        }
    }
    void candidates() {
        Efficiency cache[34];
        Mask used = 0;
        out.mask = view.actions.mask;
        out.mask.each([&](int a) {
            auto &row = out.candidate[a];
            auto &idx = out.indices[a];
            auto move = view.actions.map[a];
            int y = move.x;
            bool discard = a <= ReadyDraw, chi = a >= Chii && a < Pung, pon = a >= Pung && a < OpenKan;
            bool kan = (a >= ConcealedKan && a < Tsumo) || a == OpenKan;
            int kind = a < 37         ? 0
                       : a == 37      ? 1
                       : a < 75       ? 2
                       : a == 75      ? 3
                       : chi          ? 4
                       : pon          ? 5
                       : a < AddedKan ? 6
                       : a < Tsumo    ? 7
                       : a == OpenKan ? 8
                       : a == Ron     ? 9
                       : a == Tsumo   ? 10
                                      : 11;
            row[kind] = 1;
            row[12] = a == Nine;
            if (y != empty)
                idx[0] = dense(y) + 1;
            row[13] = chi || pon ? red(move.a) || red(move.b)
                      : kan && !(a >= AddedKan && a < Tsumo)
                          ? suit(y) < 3 && rank(y) == 5 && (a != OpenKan || !red(y))
                          : red(y);
            row[14] = s.response() && red(s.trigger_tile);
            row[15] = s.fresh() && (move.slot == 13 || (kind == 6 && normal(y) == normal(s.extra_tile)));
            if (a == Nine)
                return;
            int postBonus = bonus, postSecured = secured, m = s.melds(p);
            bool open = !s.closed(p);
            Efficiency e{};
            bool validEff = false;
            if (discard) {
                int t = dense(y);
                if (!(used & bit(y))) {
                    c[t]--;
                    cache[t] = efficiency(c, m, known);
                    c[t]++;
                    used |= bit(y);
                }
                e = cache[t];
                validEff = true;
                if (a <= DiscardDraw) {
                    shape.standard = std::min(shape.standard, e.shape.standard);
                    shape.pairs = std::min(shape.pairs, e.shape.pairs);
                    shape.orphans = std::min(shape.orphans, e.shape.orphans);
                }
                for (int j = 1; j <= 3; j++)
                    row[19 + j] = bool(safe[j] & bit(y));
                postBonus -= value(y);
            } else if (chi || pon || kan) {
                GameState next = s;
                makeMeld(next, p, a, move);
                m = next.melds(p);
                open = !next.closed(p);
                if (s.response())
                    postBonus += value(y);
                if (pon || kind == 6 || kind == 8)
                    postSecured += s.value(p, dense(y));
                if (chi) {
                    idx[1] = dense(move.a) + 1;
                    idx[2] = dense(move.b) + 1;
                    row[29 + (a - Chii) / 2] = 1;
                }
                if (kan) {
                    e = efficiency(counts(next, p), m, known);
                    validEff = true;
                } else {
                    auto options = legal(next, p);
                    auto cc = counts(next, p, true);
                    options.mask.each([&](int b) {
                        int t = dense(options.map[b].x);
                        cc[t]--;
                        auto trial = efficiency(cc, m, known);
                        cc[t]++;
                        if (!validEff || trial.shape.best() < e.shape.best() ||
                            (trial.shape.best() == e.shape.best() && trial.ukeire > e.ukeire))
                            e = trial;
                        validEff = true;
                    });
                }
            } else if (a == Pass) {
                e = current;
                validEff = true;
            } else {
                auto win = score(s, p, y, a == Tsumo, false);
                require(win.base > 0, "known score");
                if (a == Ron)
                    postBonus += value(y);
                row[27] = (win.points(p == s.dealer(), a == Tsumo) + 3 * s.honba()) / 320.f;
                row[28] = 1;
            }
            if (validEff) {
                row[16] = e.shape.best() / 8.f;
                row[17] = 1;
                row[18] = e.ukeire / 136.f;
                row[19] = 1;
            }
            row[23] = open;
            row[24] = m / 4.f;
            row[25] = postBonus / 16.f;
            row[26] = postSecured / 8.f;
        });
    }
    void match() {
        auto &v = out.match;
        int i = 0;
        auto hot = [&](int a, int n) {
            v[i + a] = 1;
            i += n;
        };
        auto seat = [&](int j) { return (j + p) & 3; };
        for (int j = 0; j < 4; j++)
            v[i++] = s.scores[seat(j)] / 250.f;
        for (int j = 1; j < 4; j++)
            v[i++] = (s.scores[p] - s.scores[seat(j)]) / 250.f;
        for (int j = 0; j < 4; j++)
            hot(s.placement(seat(j)) - 1, 4);
        for (int j = 0; j < 4; j++)
            hot(s.wind(seat(j)) - 27, 4);
        hot(s.round() / 4, 3);
        hot(s.round() % 4, 4);
        v[i++] = s.left() / 70.f;
        v[i++] = s.honba() / 63.f;
        v[i++] = s.sticks() / 63.f;
        for (int j = 0; j < 4; j++)
            hot(s.riichi(seat(j)), 4);
        for (int j = 0; j < 4; j++)
            v[i++] = !s.closed(seat(j));
        for (int j = 0; j < 4; j++)
            v[i++] = s.melds(seat(j)) / 4.f;
        for (int j = 0; j < 4; j++)
            v[i++] =
                (13 - 3 * s.melds(seat(j)) + (seat(j) == s.actor() && s.phase() != DiscardResponse)) / 14.f;
        const Mask structural =
            own ? (s.phase() == AfterCall ? 0 : waits(s, p)) : (shape.best() == 0 ? current.improving : 0);
        v[i++] = bool(log.river[p] & structural);
        v[i++] = (s.furiten_status >> p) & 1;
        v[i++] = (s.furiten_status >> (p + 4)) & 1;
        for (int a : {shape.standard, shape.pairs, shape.orphans})
            v[i++] = a == 99 ? 0 : a / 8.f;
        for (int a : {shape.standard, shape.pairs, shape.orphans})
            v[i++] = a != 99;
        hot(s.phase() - AfterDraw, 5);
        hot(rel(s.actor(), p), 4);
        for (int j = 0; j < 4; j++)
            hot(seat(j), 4);
        hot(rel(s.dealer(), p), 4);
        v[i++] = shape.best() / 8.f;
        v[i++] = current.ukeire / 136.f;
        v[i++] = !own;
        bool ready = false;
        for (int a = Ready; a <= ReadyDraw; a++)
            ready |= out.mask.has(a);
        v[i++] = ready;
        v[i++] = log.first[p];
        v[i++] = (s.phase() == AfterDraw && !s.left()) || (s.context_flags & 1);
        v[i++] = s.phase() == AfterRinshan || (s.context_flags & 2);
        v[i++] = s.dora() / 5.f;
        v[i++] = s.fresh();
        require(i == 124, "match schema");
    }
};
} // namespace
void encode(const ObservableView &v, ActorInput &a) {
    std::memset(&a, 0, sizeof(a));
    Encoder e{v, a};
    e.publicEvents();
    e.tiles();
    e.candidates();
    e.match();
}
void privileged(const GameState &s, int p, Privileged &out) {
    out = {};
    for (int j = 0; j < 3; j++) {
        int q = (p + 1 + j) & 3;
        bool extra = q == s.actor() && s.extra_tile != empty;
        auto c = counts(s, q, extra);
        int m = s.melds(q);
        Mask mask = extra ? 0 : waits(s, q);
        for (int t = 0; t < 34; t++) {
            out.x[j * 3][t] = c[t] / 4.f;
            out.x[j * 3 + 2][t] = bool(mask & bit(tile(t)));
        }
        for (int i = m * 3; i < 13 + extra; i++) {
            int y = i == 13 ? s.extra_tile : s.hands[q][i];
            if (red(y))
                out.x[3 * j + 1][dense(y)] = 1;
        }
        int sh = shanten(c, m).best();
        if (extra && sh >= 0 && s.riichi(q) >= 2)
            sh = shanten(counts(s, q), m).best();
        out.scalars[j] = sh / 8.f;
        out.scalars[3 + j] = 1;
        out.scalars[6 + j] = (s.furiten_status >> q) & 1;
        out.scalars[9 + j] = (s.furiten_status >> (q + 4)) & 1;
    }
    for (int i = s.live(); i < 84; i++) {
        if ((i >= 70 && i < 70 + s.kans()) || (i >= 74 && i < 74 + s.dora()))
            continue;
        int g = i < 70 - s.kans() ? 9 : 11, y = s.wall[i];
        out.x[g][dense(y)] += .25f;
        if (red(y))
            out.x[g + 1][dense(y)] = 1;
    }
}
} // namespace mj
