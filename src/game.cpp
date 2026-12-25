#include "mahjong/game.hpp"
#include <limits>
namespace mj {
namespace {
void credit(GameState &s, int p, int n) {
    int v = s.scores[p] + n;
    require(v >= INT16_MIN && v <= INT16_MAX, "score overflow");
    s.scores[p] = int16_t(v);
}
void expire(GameState &s) {
    for (int p = 0; p < 4; p++)
        if (s.riichi(p) == 2)
            s.riichi(p, 3);
}
void reveal(GameState &s) {
    require(s.dora() < 5, "dora count");
    s.wall_metadata += 1024;
    append(s, s.actor(), 32);
}
void pending(GameState &s) {
    if (s.dora() <= s.kans())
        reveal(s);
}
void replacement(GameState &s, int p, bool closed) {
    require(s.left() > 0 && s.kans() < 4, "no kan available");
    expire(s);
    pending(s);
    s.extra_tile = s.wall[70 + s.kans()];
    s.wall_metadata += 128;
    if (closed)
        reveal(s);
    s.turn(p, AfterRinshan);
    s.trigger_tile = empty;
    s.context_flags = 0;
    refresh(s, p);
}
Mask forbidden(const GameState &s, int p) {
    auto a = s.hands[p] + 3 * (s.melds(p) - 1);
    int x = normal(a[0]), lo = normal(a[1]), hi = normal(a[2]);
    Mask ban = bit(x);
    if (x < lo && rank(hi) < 9)
        ban |= bit(hi + 1);
    if (x > hi && rank(lo) > 1)
        ban |= bit(lo - 1);
    return ban;
}
bool multipleKan(const GameState &s) {
    if (s.kans() != 4)
        return false;
    int owners = 0;
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < s.melds(p); i++)
            if (s.hands[p][3 * i] >> 6 >= 2) {
                owners++;
                break;
            }
    return owners >= 2;
}
bool winds(const GameState &s) {
    if (s.discard_count != 4)
        return false;
    History h(s);
    if (h.interrupted)
        return false;
    for (auto x : h.river)
        if (x != bit(s.trigger_tile))
            return false;
    return s.trigger_tile >= 49 && s.trigger_tile <= 52;
}
void responseLegal(const GameState &s, int p, Legal &l) {
    Tile x = s.trigger_tile;
    l.add(Pass);
    if ((waits(s, p) & bit(x)) && !furiten(s, p) && score(s, p, x, false, false).base)
        l.add(Ron, {x});
    if (s.phase() == KakanResponse || !s.left() || s.riichi(p) || multipleKan(s) || s.melds(p) == 4)
        return;
    int freq[64]{};
    for (int i = 3 * s.melds(p); i < 13; i++)
        freq[s.hands[p][i]]++;
    Tile y = normal(x);
    bool five = suit(y) < 3 && rank(y) == 5;
    if (freq[y] >= 2)
        l.add(Pung, {x, 255, y, y});
    if (five && freq[y] && freq[y + 8])
        l.add(Pung + 1, {x, 255, y, Tile(y + 8)});
    if (s.kans() < 4 && freq[y] + (five ? freq[y + 8] : 0) == 3)
        l.add(OpenKan, {x});
    if (rel(p, s.actor()) != 1 || suit(x) == 3)
        return;
    for (int pos = 0; pos < 3; pos++) {
        int low = rank(y) - pos;
        if (low < 1 || low > 7)
            continue;
        int a = y - pos + (pos == 0), b = y - pos + 2 - (pos == 2);
        for (int use = 0; use <= 1; use++) {
            if (use && rank(a) != 5 && rank(b) != 5)
                continue;
            Tile u = a + (use && rank(a) == 5 ? 8 : 0), v = b + (use && rank(b) == 5 ? 8 : 0);
            if (!freq[u] || !freq[v])
                continue;
            int other = pos == 0 && low < 7 ? y + 3 : pos == 2 && low > 1 ? y - 3 : empty;
            int blocked = freq[y] + (five ? freq[y + 8] : 0);
            if (other != empty)
                blocked += freq[other] + (rank(other) == 5 ? freq[other + 8] : 0);
            if (13 - 3 * s.melds(p) - 2 > blocked)
                l.add(Chii + 2 * pos + use, {x, 255, u, v});
        }
    }
}
void selfLegal(const GameState &s, int p, Legal &l) {
    int m = s.melds(p);
    bool locked = s.riichi(p) >= 2;
    Mask ban = s.phase() == AfterCall ? forbidden(s, p) : 0;
    bool ready = !locked && s.fresh() && s.closed(p) && s.scores[p] >= 10 && s.left() >= 4;
    auto c = counts(s, p, true);
    if (ready && shanten(c, m).best() > 0)
        ready = false;
    for (int i = locked ? 13 : 3 * m; i <= 13; i++) {
        Tile x = i == 13 ? s.extra_tile : s.hands[p][i];
        int a = i == 13 && s.fresh() ? int(DiscardDraw) : identity(x);
        if ((ban & bit(x)) || l.mask.has(a))
            continue;
        Action choice{x, Tile(i)};
        l.add(a, choice);
        if (ready) {
            c[dense(x)]--;
            if (shanten(c, m).best() == 0)
                l.add(a + Ready, choice);
            c[dense(x)]++;
        }
    }
    if (!s.fresh())
        return;
    if ((waits(s, p) & bit(s.extra_tile)) && score(s, p, s.extra_tile, true, false).base)
        l.add(Tsumo, {s.extra_tile, 13});
    if (s.phase() == AfterDraw && s.discard_count < 4 && !m && History(s).first[p]) {
        int n = 0;
        for (int t = 0; t < 34; t++)
            n += c[t] && edge(t);
        if (n >= 9)
            l.add(Nine);
    }
    if (!s.left() || s.kans() == 4)
        return;
    for (int t = 0; t < 34; t++)
        if (c[t] == 4 && m < 4) {
            if (locked) {
                if (dense(s.extra_tile) != t)
                    continue;
                c[t] = 0;
                bool same = waits(c, m + 1) == waits(s, p);
                c[t] = 4;
                if (!same)
                    continue;
            }
            l.add(ConcealedKan + t, {tile(t)});
        }
    if (!locked)
        for (int i = 0; i < 3 * m; i += 3) {
            auto a = s.hands[p] + i;
            if (a[0] >> 6 != 1 || normal(a[0]) != normal(a[1]))
                continue;
            int t = dense(a[0]);
            for (int j = 3 * m; j <= 13; j++) {
                Tile x = j == 13 ? s.extra_tile : s.hands[p][j];
                if (dense(x) == t) {
                    l.add(AddedKan + t, {x, Tile(j)});
                    break;
                }
            }
        }
}
} // namespace
bool furiten(const GameState &s, int p) {
    return (s.furiten_status & (17 << p)) || (History(s).river[p] & waits(s, p));
}
Legal legal(const GameState &s, int p) {
    require(unsigned(p) < 4 && s.phase() >= AfterDraw && s.phase() <= KakanResponse &&
                ((p == s.actor()) != s.response()),
            "invalid decision boundary");
    Legal l;
    if (s.response())
        responseLegal(s, p, l);
    else
        selfLegal(s, p, l);
    require(l.mask.size() > 0, "empty mask");
    return l;
}
// Pure hand change, also used for candidate projection. No wall access.
void makeMeld(GameState &s, int p, int a, Action act) {
    auto h = s.hands[p];
    int offset = s.melds(p) * 3;
    bool add = a >= AddedKan && a < Tsumo, closed = a >= ConcealedKan && a < AddedKan;
    bool call = a >= Chii && a < OpenKan;
    Tile x = act.x, y = normal(x), rest[14];
    int n = 0;
    bool r = false, takeA = false, takeB = false;
    for (int i = offset; i < 13 + (add || closed); i++) {
        Tile v = i == 13 ? s.extra_tile : h[i];
        if (call) {
            if (!takeA && v == act.a) {
                takeA = true;
                continue;
            }
            if (!takeB && v == act.b) {
                takeB = true;
                continue;
            }
        } else if (normal(v) == y) {
            r |= red(v);
            continue;
        }
        rest[n++] = v;
    }
    if (add) {
        int j = 0;
        while (j < offset && (normal(h[j]) != y || normal(h[j + 1]) != y))
            j += 3;
        require(j < offset, "pon missing");
        h[j] = id(h[j]) | 128;
        h[j + 2] = (r ? x : id(h[j + 2])) | 64;
        append(s, p, 30, x);
    } else {
        require(offset <= 9, "too many melds");
        int source = closed ? p : s.actor();
        h[offset] = (closed ? y : x) | ((closed ? 3 : call ? 1 : 2) << 6);
        h[offset + 1] = (call ? act.a : r ? y + 8 : y) | (source << 6);
        h[offset + 2] = call ? act.b : y;
        offset += 3;
        if (closed)
            append(s, p, 28, y);
        else if (a == OpenKan)
            append(s, p, 27);
        else if (a >= Pung)
            append(s, p, a == Pung ? 16 : 26);
        else
            append(s, p, chiCode[a - Chii]);
    }
    require(n + offset == 13 + call, "meld consumption mismatch");
    std::copy_n(rest, 13 - offset, h + offset);
    s.extra_tile = call ? rest[n - 1] : empty;
    s.waits[p] = invalid;
    s.trigger_tile = empty;
    s.context_flags = 0;
    s.turn(p, call ? AfterCall : Draw);
}
int adjusted(const GameState &s, int p) {
    constexpr int offsets[] = {400, 100, -100, -200};
    return s.scores[p] - 300 + offsets[s.placement(p) - 1];
}
Result settle(GameState &s, Result r) {
    require(s.phase() != EndHand && s.phase() != EndGame && r.type != Ongoing, "invalid settlement");
    int d = s.dealer(), h = s.honba(), sticks = s.sticks(), round = s.round();
    bool repeat = true, abort = r.type >= AbortNine;
    auto pay = [&](int from, int to, int n) {
        r.delta[from] -= n;
        r.delta[to] += n;
    };
    auto tsumo = [&](int p, int base, int extra) {
        for (int j = 0; j < 4; j++)
            if (j != p)
                pay(j, p, ((p == d || j == d ? 2 : 1) * base + 99) / 100 + extra);
    };
    if (r.type == Win) {
        repeat = r.winners & (1 << d);
        bool self = r.loser < 0;
        int start = self ? s.actor() : (r.loser + 1) & 3;
        int extra = h;
        for (int k = 0; k < 4; k++) {
            int p = (start + k) & 3;
            if (!(r.winners >> p & 1))
                continue;
            auto &a = r.scores[p];
            require(a.base > 0, "unscored winner");
            r.delta[p] += 10 * sticks;
            sticks = 0;
            int points = a.points(p == d, self);
            if (a.liable >= 0) {
                int split = self ? 0 : points / 2;
                if (split)
                    pay(r.loser, p, split);
                pay(a.liable, p, points - split + 3 * extra);
            } else if (self)
                tsumo(p, a.base, extra);
            else
                pay(r.loser, p, points + 3 * extra);
            extra = 0;
        }
        h = repeat ? h + 1 : 0;
    } else if (r.type == Exhaustive) {
        History log(s);
        int ready = 0;
        for (int p = 0; p < 4; p++) {
            if (waits(s, p)) {
                r.tenpai |= 1 << p;
                ready++;
            }
            bool qualifies = log.river[p] != 0;
            for (auto &e : log)
                if (e.kind == Discard && e.player == p && (e.claimed || !edge(dense(e.primary))))
                    qualifies = false;
            if (qualifies)
                r.winners |= 1 << p;
        }
        if (r.winners) {
            r.type = Nagashi;
            for (int p = 0; p < 4; p++)
                if (r.winners >> p & 1)
                    tsumo(p, 2000, 0);
        } else if (ready && ready < 4)
            for (int p = 0; p < 4; p++)
                r.delta[p] += (r.tenpai >> p & 1) ? 30 / ready : -30 / (4 - ready);
        repeat = r.tenpai & (1 << d);
        h++;
    } else
        h++;
    int top = 0;
    bool end = false;
    for (int p = 0; p < 4; p++) {
        credit(s, p, r.delta[p]);
        end |= s.scores[p] < 0;
        if (s.scores[p] > s.scores[top])
            top = p;
    }
    if (round >= 7 && !abort) {
        bool target = s.scores[top] >= 300;
        end |= repeat ? (top == d && target) : (target || round == 11);
    }
    if (end) {
        credit(s, top, 10 * sticks);
        r.delta[top] += 10 * sticks;
        sticks = 0;
    }
    s.match(round + (!repeat && !end), h, sticks);
    s.turn(s.actor(), end ? EndGame : EndHand);
    s.trigger_tile = empty;
    return r;
}
namespace {
Result selfStep(GameState &s, int a) {
    int p = s.actor();
    auto act = legal(s, p).get(a);
    if (a == Nine)
        return settle(s, {AbortNine});
    if (a == Tsumo) {
        Result r{Win, 1 << p, -1, 0, s.extra_tile};
        r.scores[p] = score(s, p, s.extra_tile, true);
        return settle(s, r);
    }
    if (a >= AddedKan) {
        s.trigger_tile = act.x;
        s.turn(p, KakanResponse);
        return {};
    }
    if (a >= ConcealedKan) {
        makeMeld(s, p, a, act);
        replacement(s, p, true);
        return {};
    }
    pending(s);
    if (a >= Ready) {
        append(s, p, 31);
        s.riichi(p, 1);
    } else if (s.riichi(p) == 2)
        s.riichi(p, 3);
    if (act.slot != 13) {
        s.hands[p][act.slot] = s.extra_tile;
        s.waits[p] = invalid;
    }
    s.extra_tile = empty;
    append(s, p, act.x, empty, act.slot == 13 && s.fresh());
    s.furiten_status &= ~(1 << p);
    s.trigger_tile = act.x;
    s.context_flags = s.phase() == AfterRinshan ? 2 : (s.phase() == AfterDraw && s.left() == 0);
    s.turn(p, DiscardResponse);
    refresh(s, p);
    return {};
}
} // namespace
Result step(GameState &s, const Choices &choices) {
    int owner = s.actor();
    if (!s.response())
        return selfStep(s, choices[owner]);
    int winners = 0, caller = -1, priority = 0;
    Tile missed = 0;
    Action selected;
    for (int k = 1; k <= 3; k++) {
        int p = (owner + k) & 3, a = choices[p];
        Action act = legal(s, p).get(a);
        if (a == Ron)
            winners |= 1 << p;
        else if (waits(s, p) & bit(s.trigger_tile))
            missed |= 1 << (p + (s.riichi(p) >= 2 ? 4 : 0));
        int level = a == Pass || a == Ron ? 0 : a >= Pung ? 2 : 1;
        if (level > priority) {
            priority = level;
            caller = p;
            selected = act;
        }
    }
    bool added = s.phase() == KakanResponse;
    if (winners) {
        if (s.riichi(owner) == 1)
            s.riichi(owner, 0);
        if (std::popcount(unsigned(winners)) == 3)
            return settle(s, {TripleRon});
        Result r{Win, winners, owner, 0, s.trigger_tile, added};
        for (int p = 0; p < 4; p++)
            if (winners >> p & 1)
                r.scores[p] = score(s, p, s.trigger_tile, false);
        return settle(s, r);
    }
    s.furiten_status |= missed;
    if (added) {
        makeMeld(s, owner, AddedKan + dense(s.trigger_tile), {s.trigger_tile});
        replacement(s, owner, false);
        return {};
    }
    if (s.riichi(owner) == 1) {
        s.match(s.round(), s.honba(), s.sticks() + 1);
        credit(s, owner, -10);
        s.riichi(owner, 2);
        if ((s.riichi_status & 0xaa) == 0xaa)
            return settle(s, {FourReady});
    }
    if (multipleKan(s))
        return settle(s, {FourKan});
    if (caller >= 0) {
        int a = choices[caller];
        expire(s);
        makeMeld(s, caller, a, selected);
        if (a == OpenKan)
            replacement(s, caller, false);
        return {};
    }
    if (winds(s))
        return settle(s, {FourWind});
    if (!s.left())
        return settle(s, {Exhaustive});
    draw(s, (owner + 1) & 3);
    return {};
}
} // namespace mj
