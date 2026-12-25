#pragma once
#include "observation.hpp"
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace mj {
struct Architecture {
    int d = 32, blocks = 2, t = 16, w = 64, g = 128, a = 32, groups = 4;
    bool privileged = false;
    bool operator==(const Architecture &) const = default;
};
struct PPO {
    float rate = .0003f, beta1 = .9f, beta2 = .999f, eps = 1e-5f, clip = .2f, critic = .5f, entropy = .01f,
          norm = .5f, lambda = .98f, kl = .02f;
    std::array<float, 4> rewards{2, 1, 0, -3};
};
using Logits = std::array<float, numActions>;
struct Prediction {
    float logp[numActions], placement[4];
    float value(const PPO &) const;
    int choose(const PolicyMask &, Rng &, bool greedy = false) const;
};
struct Target {
    int action, rank;
    float oldLogP, advantage;
};
struct Metrics {
    double policy = 0, critic = 0, entropy = 0, kl = 0, clipped = 0, grad = 0;
};
struct Batch {
    std::vector<ActorInput> actor;
    std::vector<Privileged> hidden;
    void resize(size_t n, bool priv) {
        actor.resize(n);
        hidden.resize(priv ? n : 0);
    }
    void fill(size_t i, const GameState &s, int p);
};
class Network {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Architecture arch;
    std::string device;
    Network(Architecture, PPO, std::string device, uint64_t seed, int threads = 1);
    ~Network();
    Network(Network &&) noexcept;
    std::vector<Prediction> predict(const Batch &, bool critic = true, bool dense = false,
                                    std::vector<Logits> *inspect = nullptr);
    bool hasOptimizer() const;
    Metrics train(const Batch &, std::span<const Target>, bool dense = false);
    std::vector<float> parameters() const;
    std::vector<float> gradients() const;
    size_t size() const;
    void save(const std::string &file, const std::string &metadata, bool optimizer) const;
    static std::string metadata(const std::string &file);
    void load(const std::string &file, bool optimizer);
    static bool metal();
    static std::string version();
};
} // namespace mj
