#include "mahjong/ai/observer.hpp"
#include <cmath>
#include <sstream>
namespace mj {
namespace {
Config configuration(const std::string &path) {
    Config c;
    std::string text = Network::metadata(path);
    require(text.starts_with("schema=1\n"), "missing model configuration");
    std::istringstream in(text);
    c.read(in);
    c.validate();
    return c;
}
Decision describe(const GameState &s, int p, const ActorInput &a, const Legal &moves,
                  const Prediction *pred, const Logits *logits) {
    Decision d;
    d.phase = s.phase();
    d.shape = std::lround(a.match[115] * 8);
    // Reconstruct the pre-draw 13-tile view using only public availability.
    // After a call there is no corresponding 13-tile decision.
    if (s.phase() != AfterCall) {
        Counts known{};
        for (int t = 0; t < 34; ++t)
            known[t] = 4 - std::lround(a.x[71][t] * 4);
        auto e = efficiency(counts(s, p), s.melds(p), known);
        d.baseShape = e.shape.best();
        d.ukeire = e.ukeire;
        if (d.baseShape == 0)
            d.waits = e.improving;
    }
    moves.mask.each([&](int id) {
        auto &m = moves.map[id];
        Candidate c{id, m, logits ? (*logits)[id] : 0, pred ? std::exp(pred->logp[id]) : 1};
        const auto &f = a.candidate[id];
        if (f[17])
            c.shanten = std::lround(8 * f[16]);
        if (f[19])
            c.ukeire = std::lround(136 * f[18]);
        c.bonus = std::lround(16 * f[25]);
        c.secured = std::lround(8 * f[26]);
        c.points = std::lround(32000 * f[27]);
        if (id <= ReadyDraw) {
            int t = dense(m.x);
            for (int j = 0; j < 3; j++) {
                c.safe |= int(f[20 + j]) << j;
                c.sujiLow |= int(a.x[53 + j][t]) << j;
                c.sujiHigh |= int(a.x[57 + j][t]) << j;
                c.blocked |= int(a.x[60 + j][t]) << j;
            }
        }
        d.options.push_back(c);
    });
    std::stable_sort(d.options.begin(), d.options.end(),
                     [](auto &x, auto &y) { return x.probability > y.probability; });
    return d;
}
} // namespace
Observer::Observer(const std::string &path, uint64_t seed, bool greedyMode)
    : cfg(configuration(path)), net(cfg.arch, cfg.ppo, "cpu", 0, 1), greedy(greedyMode) {
    net.load(path, false);
    restart(seed);
}
void Observer::restart(uint64_t seed) {
    steps = 0;
    totals = {};
    answers = {};
    deals = stream(seed, 0, 0, 0);
    for (int p = 0; p < 4; p++) {
        current[p].reset();
        last[p].reset();
        meaningful[p].reset();
    }
    for (int p = 0; p < 4; p++)
        samples[p] = stream(seed, 0, 0, p + 1);
    state = start(deals);
    openHand();
}
void Observer::openHand() {
    round = state.round();
    honba = state.honba();
    sticks = state.sticks();
    result = {};
    for (int p = 0; p < 4; p++) {
        refresh(state, p);
        opening[p] = state.scores[p];
    }
    prepare();
}
void Observer::prepare() {
    Batch batch;
    int n = 0;
    Legal moves[4];
    for (int p = 0; p < 4; p++)
        if (state.response() != (state.actor() == p)) {
            moves[p] = legal(state, p);
            n += moves[p].mask.size() > 1;
        }
    batch.resize(n, false);
    int j = 0;
    for (int p = 0; p < 4; p++)
        if (moves[p].mask.size() > 1)
            batch.fill(j++, state, p);
    std::vector<Logits> raw;
    std::vector<Prediction> predictions;
    if (n)
        predictions = net.predict(batch, false, cfg.dense, &raw);
    j = 0;
    for (int p = 0; p < 4; p++) {
        auto &mask = moves[p].mask;
        if (!mask.size())
            continue;
        auto &d = current[p];
        if (mask.size() == 1) {
            ActorInput input;
            encode(ObservableView(state, p), input);
            d = describe(state, p, input, moves[p], nullptr, nullptr);
            d->selected = d->options.front().id;
        } else {
            d = describe(state, p, batch.actor[j], moves[p], &predictions[j], &raw[j]);
            d->selected = predictions[j].choose(mask, samples[p], greedy);
            j++;
        }
        d->step = steps + 1;
        d->hand = totals.hands + 1;
        answers[p] = d->selected;
    }
}
void Observer::advance() {
    if (done())
        return;
    if (handOver()) {
        deal(state, deals);
        openHand();
        return;
    }
    // All responses were selected against exactly the same pre-step state.
    for (int p = 0; p < 4; p++)
        if (current[p]) {
            if (!current[p]->forced())
                meaningful[p] = current[p];
            last[p] = std::move(current[p]);
            current[p].reset();
        }
    int owner = state.actor();
    bool pending = state.response() && state.riichi(owner) == 1;
    result = step(state, answers);
    ++steps;
    if (pending && state.riichi(owner) >= 2)
        ++totals.riichi[owner];
    if (handOver()) {
        ++totals.hands;
        if (result.type == Win) {
            for (int p = 0; p < 4; p++)
                totals.wins[p] += (result.winners >> p) & 1;
            if (result.loser >= 0)
                ++totals.dealIns[result.loser];
        }
        return;
    }
    int p = state.actor();
    if (state.phase() == AfterRinshan)
        ++totals.kans[p];
    if (state.phase() == AfterCall || (state.phase() == AfterRinshan && answers[p] == OpenKan))
        ++totals.calls[p];
    prepare();
}
Frame Observer::frame(int p) const {
    require(unsigned(p) < 4, "observer seat");
    Frame f{};
    auto &v = f.visible;
    f.self = p;
    f.step = steps;
    f.totals = totals;
    f.round = round;
    f.honba = honba;
    f.result = result;
    f.openingSticks = sticks;
    std::copy_n(opening, 4, f.openingScores);
    std::copy_n(state.scores, 4, v.scores);
    v.turn_metadata = state.turn_metadata;
    v.match_metadata = state.match_metadata;
    v.wall_metadata = state.wall_metadata;
    v.riichi_status = state.riichi_status;
    v.trigger_tile = state.trigger_tile;
    v.last_discard_pos = state.last_discard_pos;
    v.history_pos = state.history_pos;
    v.discard_count = state.discard_count;
    std::copy_n(state.wall + 74, state.dora(), v.wall + 74);
    std::copy_n(state.history, state.history_pos, v.history);
    std::copy_n(state.tsumogiri, (state.discard_count + 7) / 8, v.tsumogiri);
    if (v.discard_count % 8)
        v.tsumogiri[v.discard_count / 8] &= (1 << (v.discard_count % 8)) - 1;
    v.extra_tile = empty;
    for (int j = 0; j < 4; j++) {
        bool face = j == p || (result.type == Win && (result.winners & (1 << j)));
        v.waits[j] = invalid;
        std::copy_n(state.hands[j], face ? 13 : 3 * state.melds(j), v.hands[j]);
        if (j == state.actor() && face)
            v.extra_tile = state.extra_tile;
    }
    return f;
}
const Decision *Observer::decision(int p, int age) const {
    require(unsigned(p) < 4 && unsigned(age) <= 2, "observer selection");
    auto &item = age == 0 ? current[p] : age == 1 ? last[p] : meaningful[p];
    return item ? &*item : nullptr;
}
std::optional<Prediction> Observer::critic(int p, bool allowPrivileged) {
    if (!decision(p) || (cfg.arch.privileged && !allowPrivileged))
        return {};
    // An independent read-only pass, after action selection. Never consumes RNG.
    Batch b;
    b.resize(1, cfg.arch.privileged);
    b.fill(0, state, p);
    return net.predict(b, true, cfg.dense)[0];
}
} // namespace mj
