#include "mahjong/ai/training.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
using namespace mj;
#define CHECK(x) require((x), #x)
namespace {
bool near(double x, double y, double e = 2e-5) {
    return std::abs(x - y) < e;
}
void advantages() {
    // Independent forward sum of future TD errors for interleaved, uneven seat paths.
    GameState final[2]{};
    for (auto &g : final) {
        g.turn(2, EndGame);
        g.scores[0] = 280;
        g.scores[2] = 260;
        g.scores[1] = 220;
        g.scores[3] = 240;
    }
    for (float lambda : {0.f, .9f, .98f, 1.f}) {
        PPO p;
        p.lambda = lambda;
        Rollout rollout(2, 1 << 20);
        Rng rng(333);
        for (int i = 0; i < 128; i++) {
            Record r{};
            r.game = rng() % 2;
            r.player = rng() % 4;
            r.value = int(rng() % 40) / 10.f - 2;
            rollout.add(r);
        }
        std::vector<double> raw;
        constexpr double reward[] = {2, -3, 1, 0};
        for (size_t i = 0; i < rollout.data.size(); i++) {
            auto &a = rollout.data[i];
            double prev = a.value, sum = 0, discount = 1;
            for (size_t j = i + 1; j < rollout.data.size(); j++) {
                auto &b = rollout.data[j];
                if (b.game != a.game || a.player != b.player)
                    continue;
                sum += discount * (b.value - prev);
                prev = b.value;
                discount *= lambda;
            }
            raw.push_back(sum + discount * (reward[a.player] - prev));
        }
        double mu = std::accumulate(raw.begin(), raw.end(), 0.) / raw.size(), var = 0;
        for (double a : raw)
            var += (a - mu) * (a - mu) / raw.size();
        rollout.finish(final, p);
        for (size_t i = 0; i < raw.size(); i++)
            CHECK(near(rollout.data[i].advantage, (raw[i] - mu) / std::sqrt(var + 1e-8)));
    }
}
} // namespace
int main() {
    advantages();
    PPO pp;
    pp.norm = .01;
    Architecture arch;
    arch.privileged = true;
    Network net(arch, pp, "cpu", 197);
    CHECK(!net.hasOptimizer());
    Rng rng(137);
    Batch batch;
    batch.resize(64, true);
    for (int i = 0; i < 64; i += 2) {
        auto s = start(rng);
        for (int j = 0; j < i; j++) {
            if (s.phase() == EndHand || s.phase() == EndGame)
                break;
            Choices a{Pass, Pass, Pass, Pass};
            if (!s.response())
                a[s.actor()] = 37;
            step(s, a);
        }
        int p = s.actor();
        batch.fill(i, s, p);
        // Exchange one concealed opponent tile with a future live draw.
        int q = (p + 2) % 4;
        std::swap(s.hands[q][0], s.wall[s.live() + 1]);
        s.waits[q] = invalid;
        s.furiten_status ^= 17 << q;
        std::swap(s.wall[79], s.wall[83]);
        batch.fill(i + 1, s, p);
        CHECK(!std::memcmp(&batch.actor[i], &batch.actor[i + 1], sizeof(ActorInput)));
    }
    std::vector<Logits> raw;
    auto prob = net.predict(batch, true, false, &raw);
    auto actorOnly = net.predict(batch, false);
    CHECK(!net.hasOptimizer());
    std::vector<Target> labels;
    double entropy = 0, ce = 0, policy = 0, kl = 0, clipped = 0;
    for (int i = 0; i < 64; i++) {
        auto &mask = batch.actor[i].mask;
        double Z = 0, expected = 0, mass = 0;
        for (int j = 0; j < 4; j++) {
            mass += prob[i].placement[j];
            expected += prob[i].placement[j] * pp.rewards[j];
        }
        CHECK(near(mass, 1) && near(expected, prob[i].value(pp)));
        mask.each([&](int j) { Z += std::exp(double(raw[i][j])); });
        mask.each([&](int j) {
            CHECK(raw[i][j] == raw[i ^ 1][j] && prob[i].logp[j] == prob[i ^ 1].logp[j]);
            CHECK(actorOnly[i].logp[j] == prob[i].logp[j]);
            double p = std::exp(double(raw[i][j])) / Z;
            CHECK(near(std::exp(prob[i].logp[j]), p));
            entropy -= p * std::log(p);
        });
        int j = prob[i].choose(mask, rng, true);
        double ratio = std::array{.65, 1.35, 1.05, .95}[i % 4], adv = i % 8 < 4 ? 1 : -.8;
        double old = prob[i].logp[j] - std::log(ratio);
        labels.push_back({j, i % 4 + 1, float(old), float(adv)});
        policy -= std::min(ratio * adv, std::clamp(ratio, .8, 1.2) * adv);
        ce -= std::log(prob[i].placement[i % 4]);
        kl += ratio - 1 - std::log(ratio);
        clipped += std::abs(ratio - 1) > .2;
    }
    auto old = net.parameters();
    auto m = net.train(batch, labels);
    CHECK(near(m.policy, policy / 64) && near(m.critic, ce / 64) && near(m.entropy, entropy / 64) &&
          near(m.kl, kl / 64) && near(m.clipped, clipped / 64));
    auto grad = net.gradients(), next = net.parameters();
    double norm = 0;
    for (size_t i = 0; i < old.size(); i++) {
        norm += double(grad[i]) * grad[i];
        // Adam's first bias-corrected moments are g and g squared.
        CHECK(near(next[i], old[i] - pp.rate * grad[i] / (std::abs(grad[i]) + pp.eps), 1e-6));
    }
    CHECK(m.grad > pp.norm && near(std::sqrt(norm), pp.norm, 2e-6));
    auto damaged = batch;
    damaged.actor[0].mask.bits[2] |= 1ULL << 63;
    bool fail = false;
    try {
        net.predict(damaged);
    } catch (...) {
        fail = true;
    }
    CHECK(fail);
    std::cout << "verified forward TD sums, FP64 losses, gradient norm and " << grad.size()
              << " Adam entries\n";
}
