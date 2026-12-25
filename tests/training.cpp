#include "mahjong/ai/training.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
using namespace mj;
#define CHECK(x) require((x), #x)
int main() {
    Config c;
    c.games = 4;
    c.workers = 2;
    c.epochs = 1;
    c.minibatch = 128;
    c.validate();
    std::istringstream in(c.serialize());
    Config clone;
    clone.read(in);
    CHECK(clone.serialize() == c.serialize());
    PPO pp;
    pp.lambda = 1;
    GameState final{};
    final.turn(1, EndGame);
    Rollout test(1, 3 * sizeof(Record));
    Record r{};
    r.value = 1;
    test.add(r);
    r.player = 3;
    r.value = -1;
    test.add(r);
    r.player = 0;
    r.value = 0;
    test.add(r);
    test.finish(std::span(&final, 1), pp);
    CHECK(test.data[0].next == 2 && test.data[1].next == UINT32_MAX && test.data[1].rank == 4);
    CHECK(std::abs(test.data[0].advantage - 2 / std::sqrt(26.)) < 1e-5);
    bool cap = false;
    try {
        test.add(r);
    } catch (...) {
        cap = true;
    }
    CHECK(cap);
    Network model(c.arch, c.ppo, "cpu", c.seed);
    auto original = model.parameters();
    Rollout data(c.games, 10000000);
    Stats st;
    auto games = play(c, model, nullptr, &data, st);
    for (auto &g : games)
        CHECK(g.phase() == EndGame);
    CHECK(model.parameters() == original && data.data.size() == st.meaningful && st.forced > 0 &&
          st.frozen == 0);
    CHECK(st.cohortCE > 1.1 && st.cohortCE < 1.8 && st.cohortBrier > .5 && st.cohortBrier < 1 &&
          st.cohortECE >= 0 && st.cohortECE <= 1);
    std::cout << "pure " << data.data.size() << " play " << st.play << "s, " << st.hands << " hands"
              << std::endl;
    Batch b;
    b.resize(16, false);
    for (int j = 0; j < 16; j++) {
        auto &a = data.data[j * 19];
        b.fill(j, a.state, a.player);
    }
    auto pred = model.predict(b);
    for (int j = 0; j < 16; j++) {
        auto &a = data.data[j * 19];
        CHECK(std::abs(pred[j].logp[a.action] - a.logp) < 1e-5 &&
              std::abs(pred[j].value(c.ppo) - a.value) < 1e-5);
    }
    optimize(c, model, data, st);
    CHECK(model.parameters() != original && c.updates > 1 && c.samples == data.data.size() && c.cycle == 1);
    std::cout << "PPO " << st.train << "s " << c.updates << " steps, KL " << st.losses.kl << std::endl;
    Network frozen(c.arch, c.ppo, "cpu", c.seed);
    c.history = 1;
    c.seats = 2;
    Stats hs;
    Rollout mixed(c.games, 10000000);
    auto outcomes = play(c, model, &frozen, &mixed, hs);
    // Restore at a cycle boundary, then regenerate under a different
    // worker count. Only the seed, cycle and frozen assignment are needed.
    model.save("resume-test.pt", c.serialize(), true);
    Config restored;
    std::istringstream cfg(Network::metadata("resume-test.pt"));
    restored.read(cfg);
    restored.workers = 1;
    Network restarted(restored.arch, restored.ppo, "cpu", 0);
    restarted.load("resume-test.pt", true);
    std::filesystem::remove("resume-test.pt");
    Stats check;
    Rollout repeated(c.games, 10000000);
    auto other = play(restored, restarted, &frozen, &repeated, check);
    CHECK(repeated.data.size() == mixed.data.size() && check.frozen == hs.frozen);
    CHECK(!std::memcmp(outcomes.data(), other.data(), c.games * sizeof(GameState)));
    for (size_t i = 0; i < mixed.data.size(); i++) {
        auto &x = mixed.data[i];
        auto &y = repeated.data[i];
        CHECK(x.mask == y.mask && x.action == y.action && x.logp == y.logp && x.advantage == y.advantage);
    }
    CHECK(hs.frozen && hs.requests[1] == hs.frozen && mixed.data.size() == hs.requests[0]);
    for (int i = 0; i < 4; i++) {
        int active = 0;
        for (int p = 0; p < 4; p++)
            active += mixed.paths[4 * i + p].first != UINT32_MAX;
        CHECK(active == 2);
    }
    optimize(c, model, mixed, hs);
    CHECK(frozen.parameters() == original);
    optimize(restored, restarted, repeated, check);
    CHECK(model.parameters() == restarted.parameters());
    std::cout << "mixed " << mixed.data.size() << " current " << hs.frozen << " frozen, RSS " << peakMiB()
              << " MiB\n";
}
