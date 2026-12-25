#include "mahjong/ai/training.hpp"
#include <cmath>
#include <numeric>
namespace mj {
Rollout::Rollout(int games, size_t cap)
    : paths(4 * games), limit(std::min<size_t>(cap / sizeof(Record), UINT32_MAX - 1)) {
    data.reserve(std::min(limit, 1024 * size_t(games)));
}
void Rollout::add(Record r) {
    require(data.size() < limit,
            "rollout cap reached, cohort discarded. Reduce --games or increase --rollout-mib");
    if (data.size() == data.capacity())
        data.reserve(std::min(limit, 2 * data.capacity() + 1));
    auto &path = paths.at(4 * r.game + r.player);
    uint32_t i = data.size();
    if (path.last != UINT32_MAX)
        data[path.last].next = i;
    else
        path.first = i;
    path.last = i;
    data.push_back(r);
}
void Rollout::finish(std::span<const GameState> games, const PPO &p) {
    require(!data.empty(), "zero eligible samples");
    double mean = 0, m2 = 0;
    size_t n = 0;
    for (auto it = data.rbegin(); it != data.rend(); it++) {
        auto &r = *it;
        auto &s = games[r.game];
        require(s.phase() == EndGame, "partial trajectory");
        r.rank = s.placement(r.player);
        if (r.next == UINT32_MAX)
            r.advantage = p.rewards[r.rank - 1] - r.value;
        else {
            auto &next = data[r.next];
            require(next.game == r.game && next.player == r.player, "broken trajectory link");
            r.advantage = next.value - r.value + p.lambda * next.advantage;
        }
        if (p.lambda == 1)
            require(std::abs(r.advantage - (p.rewards[r.rank - 1] - r.value)) < .001, "GAE telescoping");
        double delta = r.advantage - mean;
        mean += delta / ++n;
        m2 += delta * (r.advantage - mean);
    }
    double scale = 1 / std::sqrt(m2 / n + 1e-8);
    for (auto &r : data)
        r.advantage = (r.advantage - mean) * scale;
}
} // namespace mj
