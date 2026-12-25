#include "mahjong/ai/network.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
using namespace mj;
#define CHECK(x) require((x), #x)
int swapIndex(int i) {
    return i < 9 ? i + 9 : i < 18 ? i - 9 : i == 34 ? 35 : i == 35 ? 34 : i;
}
int permute(int a) {
    if (a < 37)
        return swapIndex(a);
    if (a >= 38 && a < 75)
        return 38 + swapIndex(a - 38);
    if (a >= 76 && a < 144)
        return a < 110 ? 76 + swapIndex(a - 76) : 110 + swapIndex(a - 110);
    return a;
}
GameState swapSuits(GameState s) {
    auto change = [](Tile &x) {
        if (valid(x) && suit(x) < 2)
            x ^= 16;
    };
    for (auto &h : s.hands)
        for (auto &x : h)
            change(x);
    for (auto &x : s.wall)
        change(x);
    for (int i = 0; i < s.history_pos; i++)
        change(s.history[i]);
    change(s.extra_tile);
    change(s.trigger_tile);
    for (auto &m : s.waits)
        m = invalid;
    return s;
}
void compare(const auto &x, const auto &y, const Batch &b, float tol) {
    float diff = 0;
    for (size_t i = 0; i < x.size(); i++) {
        for (int j = 0; j < 4; j++)
            diff = std::max(diff, std::abs(x[i].placement[j] - y[i].placement[j]));
        b.actor[i].mask.each([&](int j) { diff = std::max(diff, std::abs(x[i].logp[j] - y[i].logp[j])); });
    }
    std::cout << "max difference " << diff << std::endl;
    CHECK(diff <= tol);
}
int main(int argc, char **) {
    Rng rng(677);
    Architecture arch;
    arch.privileged = true;
    Network cpu(arch, {}, "cpu", 77);
    std::cout << "privileged parameters " << cpu.size() << std::endl;
    Batch b;
    b.resize(12, true);
    int filled = 0;
    auto s = start(rng);
    for (int it = 0; it < 30000 && filled != 124; it++) {
        if (s.phase() == EndGame)
            s = start(rng);
        if (s.phase() == EndHand)
            deal(s, rng);
        Choices c{};
        for (int p = 0; p < 4; p++)
            if (s.response() != (s.actor() == p)) {
                auto m = legal(s, p).mask;
                int bit = 1 << s.phase();
                if (!(filled & bit)) {
                    int i = 2 * (s.phase() - AfterDraw);
                    b.fill(i, s, p);
                    b.fill(i + 1, swapSuits(s), p);
                    filled |= bit;
                }
                int k = rng() % m.size();
                m.each([&](int a) {
                    if (!k--)
                        c[p] = a;
                });
                m.each([&](int a) {
                    if ((a >= 76 && a < 144) || a == 154)
                        c[p] = a;
                });
            }
        step(s, c);
    }
    CHECK(filled == 124);
    s = start(rng);
    b.fill(10, s, 0);
    s.wall[13] = 13;
    s.furiten_status |= 2;
    b.fill(11, s, 0);
    auto before = cpu.predict(b);
    compare(before, cpu.predict(b, true, true), b, 2e-5);
    for (int i = 0; i < 10; i += 2) {
        auto &a = b.actor[i];
        auto &y = b.actor[i + 1];
        for (int j = 0; j < 157; j++) {
            CHECK(a.mask.has(j) == y.mask.has(permute(j)));
            if (a.mask.has(j))
                CHECK(std::abs(before[i].logp[j] - before[i + 1].logp[permute(j)]) < 2e-5);
            else
                CHECK(std::exp(before[i].logp[j]) == 0);
        }
    }
    b.actor[10].mask.each([&](int a) { CHECK(before[10].logp[a] == before[11].logp[a]); });
    CHECK(before[10].placement[0] != before[11].placement[0]);
    std::vector<Target> labels;
    for (int i = 0; i < 12; i++) {
        auto &f = before[i];
        int a = f.choose(b.actor[i].mask, rng);
        labels.push_back({a, i % 4 + 1, f.logp[a], i % 2 ? 1.f : -1.f});
    }
    auto old = cpu.parameters();
    auto m = cpu.train(b, labels);
    std::cout << "grad " << m.grad << " initial KL " << m.kl << std::endl;
    CHECK(m.grad > 0 && m.kl < 1e-6 && cpu.parameters() != old);
    // Compare the native convolution path and optimized matrix path,
    // including the parameter gradients on a batch of genuine decisions.
    setenv("MJ_NATIVE_TEMPORAL", "1", 1);
    setenv("MJ_NATIVE_RANK", "1", 1);
    Network native(arch, {}, "cpu", 77);
    compare(before, native.predict(b), b, 2e-5);
    auto nativeUpdate = native.train(b, labels);
    auto ref = native.gradients(), actual = cpu.gradients();
    double sq = 0;
    for (size_t i = 0; i < ref.size(); i++)
        sq += std::pow(ref[i] - actual[i], 2);
    CHECK(std::sqrt(sq) < 1e-4 && std::abs(nativeUpdate.grad - m.grad) < 1e-4);
    unsetenv("MJ_NATIVE_TEMPORAL");
    unsetenv("MJ_NATIVE_RANK");
    // A clipped advantageous increase and disadvantageous decrease.
    // With entropy and critic coefficients zero neither has a gradient.
    PPO pp;
    pp.critic = pp.entropy = 0;
    Network clipping(arch, pp, "cpu", 77);
    Batch pair;
    pair.resize(2, true);
    pair.actor[0] = pair.actor[1] = b.actor[0];
    pair.hidden[0] = pair.hidden[1] = b.hidden[0];
    auto prob = clipping.predict(pair)[0].logp[37];
    Target clipped[] = {{37, 1, prob - std::log(1.5f), 1}, {37, 4, prob - std::log(.5f), -1}};
    auto clip = clipping.train(pair, clipped);
    CHECK(clip.clipped == 1 && clip.grad == 0 && std::abs(clip.policy + .2) < 1e-5 && clip.entropy > 0);
    // Remove the ordinary counterpart of riichi, keeping its descriptor
    // reconstructible from the paired row alone.
    for (auto &x : pair.actor) {
        x.mask.bits[1] |= 1ULL << (75 - 64);
        std::copy_n(x.indices[37], 3, x.indices[75]);
        std::copy_n(x.candidate[37], 32, x.candidate[75]);
        x.candidate[75][1] = 0;
        x.candidate[75][3] = 1;
    }
    auto paired = clipping.predict(pair);
    pair.actor[0].mask.bits[0] &= ~(1ULL << 37);
    std::fill_n(pair.actor[0].candidate[37], 32, 0);
    std::fill_n(pair.actor[0].indices[37], 3, 0);
    auto unpaired = clipping.predict(pair);
    int other = -1;
    pair.actor[0].mask.each([&](int a) {
        if (a < 37)
            other = a;
    });
    CHECK(other >= 0 && std::abs((paired[0].logp[other] - paired[0].logp[75]) -
                                 (unpaired[0].logp[other] - unpaired[0].logp[75])) < 1e-5);
    pair.actor[0].candidate[75][16] = 1e7f;
    auto extreme = clipping.predict(pair);
    double mass = 0;
    for (float v : extreme[0].logp)
        mass += std::exp(v);
    CHECK(std::abs(mass - 1) < 1e-5);
    if (argc > 1) {
        Network gpu(arch, {}, "mps", 77);
        CHECK(gpu.parameters() == old);
        auto out = gpu.predict(b);
        compare(before, out, b, .002);
        compare(out, gpu.predict(b, true, true), b, .002);
        auto g = gpu.train(b, labels);
        std::cout << "mps grad " << g.grad << std::endl;
        CHECK(std::abs(m.grad - g.grad) < .005);
        auto checkGrad = [&]() {
            auto a = cpu.gradients(), d = gpu.gradients();
            double sq = 0;
            for (size_t j = 0; j < a.size(); j++)
                sq += std::pow(a[j] - d[j], 2);
            std::cout << "gradient L2 difference " << std::sqrt(sq) << std::endl;
            CHECK(std::sqrt(sq) < .004);
        };
        checkGrad();
        Batch many;
        many.resize(128, true);
        std::vector<Target> target;
        for (int i = 0; i < 128; i++) {
            int j = i % 12;
            many.actor[i] = b.actor[j];
            many.hidden[i] = b.hidden[j];
            target.push_back(labels[j]);
        }
        for (int k = 0; k < 3; k++) {
            auto u = cpu.train(many, target), v = gpu.train(many, target);
            std::cout << "CPU/MPS norm " << u.grad << " " << v.grad << std::endl;
            checkGrad();
        }
        compare(cpu.predict(b), gpu.predict(b), b, .02);
        gpu.save("gpu-test.pt", "mps", true);
        gpu.load("gpu-test.pt", true);
        std::filesystem::remove("gpu-test.pt");
    }
    auto file = "test-checkpoint.pt";
    cpu.save(file, "test", true);
    Network copy(arch, {}, "cpu", 87);
    copy.load(file, true);
    compare(cpu.predict(b), copy.predict(b), b, 0);
    cpu.train(b, labels);
    copy.train(b, labels);
    CHECK(cpu.parameters() == copy.parameters());
    std::filesystem::remove(file);
    Batch one;
    one.resize(1, true);
    one.fill(0, s, 0);
    int a = 37;
    auto base = cpu.predict(one)[0].logp[a];
    for (int i = 0; i < 8; i++) {
        Target y{a, 1, cpu.predict(one)[0].logp[a], 1};
        cpu.train(one, std::span(&y, 1));
    }
    CHECK(cpu.predict(one)[0].logp[a] > base);
}
