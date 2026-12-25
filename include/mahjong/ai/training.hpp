#pragma once
#include "network.hpp"
#include <filesystem>
#include <iosfwd>
namespace mj {
struct Config {
    Architecture arch;
    PPO ppo;
    uint64_t seed = 42, evalSeed = 910420, cycle = 0, samples = 0, updates = 0;
    int games = 256, workers = 4, batch = 256, minibatch = 256, epochs = 3, torchThreads = 1, cycles = 1,
        rolloutMiB = 512;
    int seats = 1, retain = 16, cadence = 1, milestone = 10;
    double history = 0;
    uint64_t matches = 0;
    double elapsedSeconds = 0;
    int seconds = 0; // per-invocation bounds are never inherited on resume
    bool dense = false;
    bool sample = false;
    std::string device = "auto", run = "runs/local", resume, opponent, reference;
    std::string serialize() const;
    void set(std::string key, std::string val);
    void read(std::istream &);
    void validate() const;
};
struct Record {
    GameState state;
    PolicyMask mask;
    uint32_t game, next = UINT32_MAX;
    Tile player, action, rank = 0, reserved = 0;
    float logp, value, advantage = 0;
};
static_assert(sizeof(Record) == 368);
struct Trajectory {
    uint32_t first = UINT32_MAX, last = UINT32_MAX;
};
struct Rollout {
    std::vector<Record> data;
    std::vector<Trajectory> paths;
    size_t limit;
    Rollout(int games, size_t cap);
    void add(Record);
    void finish(std::span<const GameState>, const PPO &);
};
struct Stats {
    uint64_t steps = 0, forced = 0, meaningful = 0, frozen = 0, batches[2]{}, requests[2]{}, heads[3]{},
             hands = 0, wins = 0, dealins = 0, calls = 0, riichi = 0, kans = 0, missed = 0, offered = 0,
             draws = 0, ready = 0;
    double encoding = 0, inference[2]{}, play = 0, gae = 0, train = 0, lossWeight = 0;
    Metrics losses{};
    size_t bytes = 0;
    uint64_t turnSamples[3]{}, entropySamples = 0;
    double turnShanten[3]{}, winValue = 0, decisionEntropy = 0;
    double rolloutCE = 0, rolloutBrier = 0;
    double cohortCE = 0, cohortBrier = 0, cohortECE = 0;
    uint64_t committedCalls = 0, committedKans = 0;
    double winPrincipal = 0;
    size_t activePeak = 0, reservedBytes = 0;
    uint64_t batchSlots = 0, barriers = 0;
};
std::vector<GameState> play(const Config &, Network &, Network *, Rollout *, Stats &,
                            bool evaluation = false);
void optimize(Config &, Network &, const Rollout &, Stats &);
double peakMiB();
std::string diagnosticsLine(const Stats &, bool allSeats);
void checkResources();
Rng stream(uint64_t, uint64_t, uint32_t, uint32_t);
void train(Config);
void evaluate(Config);
void benchmark(Config);
} // namespace mj
