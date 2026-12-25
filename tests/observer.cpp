#include "mahjong/ai/observer.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
static std::string contents(const std::string &f) {
    std::ifstream in(f, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
int main() {
    const std::string path = "test-observer.pt";
    Config c;
    c.games = 4;
    c.workers = 1;
    c.evalSeed = 55899;
    c.arch.privileged = true;
    Network model(c.arch, c.ppo, "cpu", 56);
    Config wrong = c;
    wrong.arch.d = 64;
    model.save(path, wrong.serialize(), false);
    bool failed = false;
    try {
        Observer invalid(path, 12);
    } catch (...) {
        failed = true;
    }
    CHECK(failed);
    model.save(path, c.serialize(), false);
    auto initial = contents(path);
    for (bool sample : {false, true}) {
        c.sample = sample;
        Stats stats;
        auto reference = play(c, model, &model, nullptr, stats, true);
        Observer observer(path, c.evalSeed, !sample);
        auto params = observer.parameters();
        auto rng = stream(c.evalSeed, 0, 0, 0);
        auto truth = start(rng);
        Result lastResult{};
        unsigned hands = 0, simultaneous = 0, tests = 0;
        for (;;) {
            Choices proposed{};
            int options = 0;
            for (int p = 3; p >= 0; p--) {
                auto view = observer.frame(p);
                auto &visible = view.visible;
                CHECK(view.totals.hands == int(hands) && view.result.type == lastResult.type);
                CHECK(visible.phase() == truth.phase() && visible.actor() == truth.actor());
                CHECK(!visible.furiten_status);
                for (int i = 0; i < 84; i++)
                    CHECK(visible.wall[i] == (i >= 74 && i < 74 + truth.dora() ? truth.wall[i] : 0));
                for (int q = 0; q < 4; q++) {
                    CHECK(visible.scores[q] == truth.scores[q]);
                    CHECK(view.result.delta[q] == lastResult.delta[q]);
                    CHECK(visible.waits[q] == invalid);
                    bool reveal = p == q || (lastResult.type == Win && (lastResult.winners >> q & 1));
                    for (int j = 0; j < 13; j++)
                        CHECK(visible.hands[q][j] ==
                              (reveal || j < 3 * truth.melds(q) ? truth.hands[q][j] : 0));
                    if (q == truth.actor())
                        CHECK(visible.extra_tile == (reveal ? truth.extra_tile : empty));
                }
                auto d = observer.decision(p);
                bool expected = !observer.handOver() && truth.response() != (p == truth.actor());
                CHECK(bool(d) == expected);
                if (!d)
                    continue;
                auto mask = legal(truth, p).mask;
                CHECK(mask.size() == int(d->options.size()) && mask.has(d->selected));
                if (!sample)
                    CHECK(d->options[0].id == d->selected);
                double sum = 0;
                for (auto &a : d->options) {
                    CHECK(mask.has(a.id) && std::isfinite(a.raw));
                    sum += a.probability;
                }
                CHECK(std::abs(sum - 1) < 1e-5);
                if (!d->forced()) {
                    options++;
                    if (++tests % 37 == 1) {
                        CHECK(!observer.critic(p, false) && observer.critic(p, true));
                        CHECK(observer.decision(p)->selected == d->selected);
                    }
                }
                proposed[p] = d->selected;
            }
            if (observer.done())
                break;
            if (observer.handOver()) {
                deal(truth, rng);
                lastResult = {};
            } else {
                simultaneous += options >= 2;
                lastResult = step(truth, proposed);
                hands += lastResult.type != Ongoing;
            }
            observer.advance();
        }
        for (int i = 0; i < 4; i++)
            CHECK(reference[0].scores[i] == truth.scores[i]);
        CHECK(truth.round() == reference[0].round() && truth.history_pos == reference[0].history_pos);
        CHECK(std::equal(truth.history, truth.history + truth.history_pos, reference[0].history));
        CHECK(!observer.hasOptimizer() && observer.parameters() == params && params == model.parameters());
        CHECK(contents(path) == initial && simultaneous > 0);
        std::cout << (sample ? "sample" : "greedy") << " matched CLI, hands=" << hands
                  << " overlapping choices=" << simultaneous << std::endl;
    }
    std::filesystem::remove(path);
}
