#include "mahjong/ai/training.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
namespace mj {
namespace {
using Clock = std::chrono::steady_clock;
template <class F> double timeIt(int times, F f) {
    auto begin = Clock::now();
    for (int i = 0; i < times; i++)
        f(i);
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
double macs(Architecture a, int len, int legal, bool critic) {
    double d = a.d, b = a.blocks, t = a.t, w = a.w, g = a.g, h = a.a;
    auto tile = 27 * (96 * d * 3 + 2 * b * d * d * 3 + 5 * d * d) + 7 * (96 * d + d * d + 3 * d * d) +
                34 * d * w + 4 * w * w;
    auto history = 4 * len * (48 * t + 15 * t * t) + 4 * 3 * t * 2 * t + 4 * t * w + 34 * (d + 2 * t) * d;
    auto fusion = 124 * w + w * w + 4 * w * g + g * g;
    auto heads = legal * ((g + 3 * d + 35) * h + h);
    auto value = (a.privileged ? 13 * 34 * w + (2 * w + 12) * w + w * w : 0) + g * w + w * h + h * 4;
    return tile + history + fusion + heads + critic * value;
}
} // namespace
void benchmark(Config c) {
    Rng rng(c.seed);
    auto s = start(rng);
    auto cc = counts(s, 0);
    auto warm = timeIt(1, [&](int) { shanten(cc, 0); });
    uint64_t checksum = 0;
    auto micro = [&](const char *label, int n, auto fn) {
        double d = timeIt(n, [&](int i) { checksum += fn(i); });
        std::cout << label << "_per_s=" << n / d << ' ';
    };
    std::cout << "seed=" << c.seed << " table_bytes=" << tableBytes << " warmup_s=" << warm << '\n';
    micro("reference", 1000, [&](int) { return reference(cc, 0).best(); });
    micro("shanten", 30000, [&](int) { return shanten(cc, 0).best(); });
    micro("ukeire", 10000, [&](int) { return efficiency(cc, 0, cc).ukeire; });
    std::array<GameState, 128> cached;
    for (auto &z : cached) {
        z = start(rng);
        refresh(z, 0);
    }
    micro("cached_waits", 300000, [&](int i) { return waits(cached[i & 127], 0); });
    micro("uncached_waits", 30000, [&](int) { return waits(cc, 0); });
    micro("legal", 10000, [&](int) { return legal(s, 0).mask.size(); });
    std::cout << std::endl;
    std::array<GameState, 5> fixtures{};
    int seats[5]{}, found = 0, nonforced = 0;
    int steps = 0, requests = 0;
    double sim = timeIt(c.games, [&](int) {
        auto game = start(rng);
        while (game.phase() != EndGame) {
            if (game.phase() == EndHand)
                deal(game, rng);
            Choices moves{};
            for (int p = 0; p < 4; p++)
                if (game.response() != (p == game.actor())) {
                    auto mask = legal(game, p).mask;
                    int n = mask.size();
                    requests += n > 1;
                    int k = rng() % n;
                    mask.each([&](int a) {
                        if (!k--)
                            moves[p] = a;
                    });
                    int j = game.phase() - 2;
                    if (!((found >> j) & 1) || (n > 1 && !(nonforced & (1 << j)))) {
                        fixtures[j] = game;
                        seats[j] = p;
                        found |= 1 << j;
                        if (n > 1)
                            nonforced |= 1 << j;
                    }
                }
            step(game, moves);
            steps++;
        }
    });
    std::cout << "sim_games=" << c.games << " hanchan_per_s=" << c.games / sim
              << " steps_per_s=" << steps / sim << " meaningful_per_s=" << requests / sim << std::endl;
    Network net(c.arch, c.ppo, c.device, c.seed, c.torchThreads);
    if (!c.resume.empty())
        net.load(c.resume, false);
    std::cout << "parameters=" << net.size()
              << " MACs_full_120_14_candidates=" << macs(c.arch, 120, 14, true) << " device=" << net.device
              << " threads=" << c.torchThreads << " batch=" << c.batch << std::endl;
    Batch batch;
    batch.resize(c.batch, c.arch.privileged);
    for (int j = 0; j < 5; j++)
        if ((found >> j) & 1) {
            int p = seats[j];
            auto &game = fixtures[j];
            auto mask = legal(game, p).mask;
            if (mask.size() == 1)
                continue;
            auto encodeTime = timeIt(4 * c.batch, [&](int i) { batch.fill(i % c.batch, game, p); });
            std::cout << "phase=" << j + 2 << " history=" << batch.actor[0].length
                      << " legal=" << mask.size() << " encode_per_s=" << 4 * c.batch / encodeTime;
            for (bool dense : {false, true}) {
                if (dense && c.batch > 512)
                    continue;
                net.predict(batch, true, dense);
                double t = timeIt(5, [&](int) {
                    auto pred = net.predict(batch, true, dense);
                    checksum += pred[0].placement[0] * 1000;
                });
                std::cout << (dense ? " dense_per_s=" : " gathered_per_s=") << 5 * c.batch / t;
            }
            std::cout << " peak_MiB=" << peakMiB() << std::endl;
        }
    std::cout << "checksum=" << checksum << " training profile available via profile mode\n";
}
} // namespace mj
