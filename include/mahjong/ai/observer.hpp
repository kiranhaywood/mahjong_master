#pragma once
#include "training.hpp"
#include <optional>
namespace mj {
// Transient inspector data. No input tensors, replay records or player-private
// state from a previous boundary are needed to display the last decision.
struct Candidate {
    int id;
    Action move;
    float raw, probability;
    int shanten = -2, ukeire = -1, bonus = 0, secured = 0, points = 0;
    int safe = 0, sujiLow = 0, sujiHigh = 0, blocked = 0;
};
struct Decision {
    int selected = -1;
    int shape = 0, baseShape = 0, ukeire = -1;
    Mask waits = 0;
    unsigned hand = 0, step = 0;
    Phase phase{};
    std::vector<Candidate> options;
    bool forced() const { return options.size() == 1; }
};
struct MatchTotals {
    int hands = 0;
    int wins[4]{}, dealIns[4]{}, riichi[4]{}, calls[4]{}, kans[4]{};
};
struct Frame {
    GameState visible;
    int self, round, honba;
    int openingScores[4]{};
    int openingSticks = 0;
    MatchTotals totals;
    Result result;
    unsigned step = 0;
    bool terminal() const { return visible.phase() == EndGame; }
};
class Observer {
    Config cfg;
    Network net;
    GameState state{};
    Rng deals, samples[4];
    Choices answers{};
    std::optional<Decision> current[4], last[4], meaningful[4];
    MatchTotals totals;
    int round = 0, honba = 0, opening[4]{}, sticks = 0;
    Result result;
    unsigned steps = 0;
    bool greedy;
    void openHand();
    void prepare();

  public:
    Observer(const std::string &path, uint64_t seed, bool greedy = true);
    const Config &settings() const { return cfg; }
    Frame frame(int p) const;
    const Decision *decision(int p, int age = 0) const;
    std::optional<Prediction> critic(int p, bool allowPrivileged);
    bool done() const { return state.phase() == EndGame; }
    bool handOver() const { return done() || state.phase() == EndHand; }
    bool isGreedy() const { return greedy; }
    void restart(uint64_t seed);
    void advance();
    bool hasOptimizer() const { return net.hasOptimizer(); }
    std::vector<float> parameters() const { return net.parameters(); }
};
} // namespace mj
