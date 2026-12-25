#include "mahjong/state.hpp"
namespace mj {
void append(GameState &s, int player, int code, int payload, bool drawn) {
    bool two = code == 28 || code == 30;
    bool instruction = (code >= 0 && code < 33);
    require(unsigned(player) < 4 && unsigned(code) < 64 && (valid(code) || instruction) &&
                s.history_pos + 1 + two <= 120,
            "history overflow or opcode");
    require(two ? (payload == id(payload) && valid(payload) && (code != 28 || !red(payload)))
                : payload == empty,
            "payload");
    if (valid(code)) {
        int i = s.discard_count;
        require(i < 86, "discard overflow");
        s.last_discard_pos = s.history_pos;
        s.tsumogiri[i >> 3] = (s.tsumogiri[i >> 3] & ~(1 << (i & 7))) | (int(drawn) << (i & 7));
        s.discard_count++;
    }
    s.history[s.history_pos++] = code | (player << 6);
    if (two)
        s.history[s.history_pos++] = payload;
}
History::History(const GameState &s) {
    int last = -1, di = 0, ind = 1;
    require(s.history_pos <= 120, "history length");
    for (int i = 0; i < s.history_pos;) {
        int h = s.history[i++], p = h >> 6, c = id(h);
        auto &e = events[size++];
        e = {Discard, p};
        if (valid(c)) {
            require(di < 86, "discard encoding");
            e.primary = c;
            e.drawn = (s.tsumogiri[di >> 3] >> (di & 7)) & 1;
            ++di;
            river[p] |= bit(c);
            first[p] = false;
            last = size - 1;
        } else if (c == 31) {
            e.kind = Riichi;
            dbl[p] = first[p] && !interrupted;
        } else if (c == 32) {
            require(ind < s.dora() && ind < 5, "unrevealed indicator");
            e.kind = Dora;
            e.primary = s.wall[74 + ind++];
        } else {
            interrupted = true;
            if (c == 28 || c == 30) {
                require(i < s.history_pos, "missing kan payload");
                int x = s.history[i++];
                require(x < 64 && valid(x) && (c == 30 || !red(x)), "kan payload");
                e.kind = c == 28 ? Ankan : Kakan;
                e.primary = x;
                if (c == 30)
                    for (int k = 0; k < size - 1; k++) {
                        auto &a = events[k];
                        if (a.player != p || a.primary == empty || normal(a.primary) != normal(x))
                            continue;
                        require(a.kind != Kakan, "duplicate added kan");
                        if (a.kind == Pon) {
                            if (suit(x) < 3 && rank(normal(x)) == 5)
                                require(int(red(a.primary)) + a.supplied + red(x) == 1,
                                        "impossible red kan");
                            e.source = a.source;
                        }
                    }
                if (c == 30)
                    require(e.source >= 0, "added kan without pon");
                e.supplied = c == 28 ? suit(x) < 3 && rank(x) == 5 : red(x);
            } else {
                require(last >= 0 && !events[last].claimed, "call without discard");
                auto &d = events[last];
                d.claimed = true;
                e.primary = d.primary;
                e.source = d.player;
                if (c == 16 || c == 26 || c == 27) {
                    e.kind = c == 27 ? Daiminkan : Pon;
                    e.supplied = c == 26 || (c == 27 && suit(e.primary) < 3 && rank(e.primary) == 5);
                    require(!e.supplied || (suit(e.primary) < 3 && rank(e.primary) == 5),
                            "invalid red pon");
                } else {
                    auto pos = std::find(std::begin(chiCode), std::end(chiCode), c) - chiCode;
                    require(pos < 6, "reserved history code");
                    e.kind = Chi;
                    e.position = pos / 2;
                    e.supplied = pos & 1;
                    int r = rank(normal(e.primary)) - e.position;
                    require(suit(e.primary) < 3 && r >= 1 && r <= 7 &&
                                (!e.supplied || (r <= 5 && r >= 3 && rank(normal(e.primary)) != 5)),
                            "invalid chi");
                }
            }
        }
    }
    for (bool &f : first)
        f &= !interrupted;
}
Counts counts(const GameState &s, int p, bool extra) {
    Counts c{};
    require(unsigned(p) < 4, "invalid seat");
    for (int i = 3 * s.melds(p); i < 13; i++) {
        auto x = s.hands[p][i];
        require(x < 64 && valid(x), "invalid concealed tile");
        ++c[dense(x)];
    }
    if (extra) {
        require(s.actor() == p && valid(s.extra_tile), "missing extra");
        ++c[dense(s.extra_tile)];
    }
    return c;
}
void draw(GameState &s, int p) {
    require(s.left() > 0, "live wall exhausted");
    s.extra_tile = s.wall[s.live()];
    s.wall_metadata++;
    s.turn(p, AfterDraw);
    s.context_flags = 0;
    s.trigger_tile = empty;
}
void deal(GameState &s, Rng &rng) {
    std::array<Tile, 136> deck;
    for (int i = 0; i < 136; i++)
        deck[i] = i % 4 == 0 && i / 4 < 27 && i / 4 % 9 == 4 ? tile(34 + i / 36) : tile(i / 4);
    std::shuffle(deck.begin(), deck.end(), rng);
    for (int p = 0; p < 4; p++) {
        std::copy_n(deck.data() + 13 * p, 13, s.hands[p]);
        s.waits[p] = invalid;
    }
    std::copy_n(deck.data() + 52, 84, s.wall);
    s.wall_metadata = 1 << 10;
    s.riichi_status = s.furiten_status = s.history_pos = s.discard_count = 0;
    s.last_discard_pos = 255;
    draw(s, s.dealer());
}
GameState start(Rng &rng) {
    GameState s{};
    for (auto &score : s.scores)
        score = 250;
    deal(s, rng);
    return s;
}
} // namespace mj
