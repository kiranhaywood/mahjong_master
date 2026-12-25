#include "mahjong/ai/training.hpp"
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <sys/resource.h>
#include <thread>
namespace mj {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
// A dispatch completes before any of its captures or state buffers are reused.
class Workers {
    std::mutex lock;
    std::condition_variable ready, done;
    std::vector<std::thread> threads;
    std::function<void(int)> task;
    int workers, remaining = 0, count = 0;
    uint64_t generation = 0;
    bool stop = false;
    std::exception_ptr error;
    void run(int id) {
        uint64_t prior = 0;
        std::unique_lock guard(lock);
        while (true) {
            ready.wait(guard, [&] { return stop || generation != prior; });
            if (stop)
                return;
            prior = generation;
            guard.unlock();
            try {
                for (int i = count * id / workers; i < count * (id + 1) / workers; i++)
                    task(i);
            } catch (...) {
                std::lock_guard g(lock);
                error = std::current_exception();
            }
            guard.lock();
            if (--remaining == 0)
                done.notify_one();
        }
    }

  public:
    explicit Workers(int n) : workers(n) {
        if (n > 1)
            for (int i = 0; i < n; i++)
                threads.emplace_back([this, i] { run(i); });
    }
    ~Workers() {
        {
            std::lock_guard guard(lock);
            stop = true;
        }
        ready.notify_all();
        for (auto &t : threads)
            t.join();
    }
    template <class F> void each(int n, F f) {
        if (workers == 1 || n < 4) {
            for (int i = 0; i < n; i++)
                f(i);
            return;
        }
        std::unique_lock guard(lock);
        task = f;
        remaining = workers;
        count = n;
        generation++;
        ready.notify_all();
        done.wait(guard, [&] { return !remaining; });
        task = {};
        if (error)
            std::rethrow_exception(error);
    }
};
} // namespace
// Cycle boundaries are deterministic restart points. No live RNG crosses one.
Rng stream(uint64_t seed, uint64_t cycle, uint32_t game, uint32_t kind) {
    std::seed_seq seq{
        uint32_t(seed), uint32_t(seed >> 32), uint32_t(cycle), uint32_t(cycle >> 32), game, kind};
    return Rng(seq);
}
namespace {
// Aggregate sufficient statistics by seat until its terminal rank is known.
// The four possible targets cost constant space regardless of match length.
struct Calibration {
    double brier[4]{}, ce[4]{}, confidence[10]{};
    unsigned top[4][10]{};
    void add(const Prediction &pred) {
        int best = 0;
        double square = 0;
        for (int i = 0; i < 4; i++) {
            if (pred.placement[i] > pred.placement[best])
                best = i;
            square += double(pred.placement[i]) * pred.placement[i];
        }
        for (int i = 0; i < 4; i++) {
            brier[i] += 1 + square - 2 * pred.placement[i];
            ce[i] -= std::log(std::max(1e-30, double(pred.placement[i])));
        }
        int bucket = std::clamp(int(10 * pred.placement[best]), 0, 9);
        confidence[bucket] += pred.placement[best];
        ++top[best][bucket];
    }
};
struct Board {
    Calibration calibration[4];
    Rng deal;
    Rng sample[4];
    Choices answers{};
    PolicyMask masks[4]{};
    bool frozen[4]{};
    int measured = -1, dealer = 0;
    Result result;
};
struct Request {
    int game, seat;
};
void diagnostics(Stats &st, const Board &b, const GameState &s, int p) {
    int a = b.answers[p];
    bool can = b.masks[p].has(Ron) || b.masks[p].has(Tsumo);
    st.offered += can;
    st.missed += can && a != Ron && a != Tsumo;
    st.calls += a >= Chii && a <= OpenKan;
    st.kans += (a >= ConcealedKan && a < Tsumo) || a == OpenKan;
    st.riichi += a >= Ready && a <= ReadyDraw;
    if (s.fresh()) {
        int turn = 0;
        for (auto &e : History(s))
            turn += e.kind == Discard && e.player == p;
        int bucket = std::min(2, turn / 6);
        st.turnSamples[bucket]++;
        st.turnShanten[bucket] += shanten(counts(s, p), s.melds(p)).best();
    }
}
} // namespace
double peakMiB() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return u.ru_maxrss / 1048576.;
#else
    return u.ru_maxrss / 1024.;
#endif
}
std::vector<GameState> play(const Config &c, Network &current, Network *frozen, Rollout *records, Stats &st,
                            bool eval) {
    require(!eval || (!records && frozen && c.games % 4 == 0),
            "balanced evaluation needs a reference and a multiple of four games");
    auto begin = Clock::now();
    Workers pool(c.workers);
    std::vector<GameState> states(c.games);
    std::vector<Board> boards(c.games);
    std::vector<int> live(c.games);
    std::iota(live.begin(), live.end(), 0);
    auto order = live;
    auto assignments = stream(c.seed, c.cycle, 0, 8);
    std::shuffle(order.begin(), order.end(), assignments);
    for (int i = 0; i < std::lround(c.games * c.history) && !eval; i++) {
        require(frozen, "missing historical policy");
        auto &b = boards[order[i]];
        int seat = assignments() % 4;
        b.frozen[seat] = true;
        if (c.seats >= 2)
            b.frozen[(seat + 1 + assignments() % 3) & 3] = true;
        if (c.seats == 3) {
            int other;
            do {
                other = assignments() % 4;
            } while (b.frozen[other]);
            b.frozen[other] = true;
        }
    }
    uint64_t seed = eval ? c.evalSeed : c.seed, cycle = eval ? 0 : c.cycle;
    pool.each(c.games, [&](int i) {
        auto &b = boards[i];
        b.deal = stream(seed, cycle, i, 0);
        states[i] = start(b.deal);
        if (eval)
            b.measured = i % 4;
        for (int p = 0; p < 4; p++) {
            b.sample[p] = stream(seed, cycle, i, p + 1);
            if (eval)
                b.frozen[p] = p != b.measured;
        }
        for (int p = 0; p < 4; p++)
            refresh(states[i], p);
    });
    std::vector<Request> queue[2];
    for (auto &q : queue)
        q.reserve(3 * c.games);
    Batch batch;
    while (!live.empty()) {
        if ((st.barriers & 63) == 0)
            checkResources();
        st.barriers++;
        st.activePeak = std::max(st.activePeak, live.size());
        pool.each(live.size(), [&](int j) {
            int i = live[j];
            auto &s = states[i];
            auto &b = boards[i];
            if (s.phase() == EndHand) {
                deal(s, b.deal);
                for (int p = 0; p < 4; p++)
                    refresh(s, p);
            }
            for (int p = 0; p < 4; p++)
                if (s.response() != (s.actor() == p))
                    b.masks[p] = legal(s, p).mask;
        });
        for (auto &q : queue)
            q.clear();
        for (int i : live) {
            auto &s = states[i];
            auto &b = boards[i];
            ++st.steps;
            for (int p = 0; p < 4; p++)
                if (s.response() != (s.actor() == p)) {
                    auto &mask = b.masks[p];
                    if (mask.size() == 1) {
                        mask.each([&](int a) { b.answers[p] = a; });
                        ++st.forced;
                    } else {
                        queue[b.frozen[p]].push_back({i, p});
                        st.meaningful++;
                        st.frozen += b.frozen[p];
                    }
                }
        }
        for (int model = 0; model < 2; model++) {
            auto &q = queue[model];
            bool trainable = !model && records;
            for (int offset = 0; offset < int(q.size()); offset += c.batch) {
                int n = std::min(c.batch, int(q.size()) - offset);
                auto startEncode = Clock::now();
                batch.resize(n, trainable && c.arch.privileged);
                pool.each(n, [&](int j) {
                    auto [i, p] = q[offset + j];
                    batch.fill(j, states[i], p);
                    require(batch.actor[j].mask == boards[i].masks[p], "request mask changed");
                });
                st.encoding += elapsed(startEncode);
                auto startPredict = Clock::now();
                auto predictions = (model ? *frozen : current).predict(batch, trainable, c.dense);
                st.inference[model] += elapsed(startPredict);
                st.batches[model]++;
                st.requests[model] += n;
                st.batchSlots += c.batch;
                for (int j = 0; j < n; j++) {
                    auto [i, p] = q[offset + j];
                    auto &b = boards[i];
                    auto &pred = predictions[j];
                    int a = pred.choose(b.masks[p], b.sample[p], eval && !c.sample);
                    if (eval && !model) {
                        b.masks[p].each([&](int action) {
                            double l = pred.logp[action];
                            st.decisionEntropy -= std::exp(l) * l;
                        });
                        st.entropySamples++;
                    }
                    b.answers[p] = a;
                    if (!model)
                        st.heads[a < 38 ? 0 : a < 146 ? 1 : 2]++;
                    if (trainable)
                        b.calibration[p].add(pred);
                    if (trainable)
                        records->add({states[i], b.masks[p], uint32_t(i), UINT32_MAX, Tile(p), Tile(a), 0,
                                      0, pred.logp[a], pred.value(c.ppo)});
                }
            }
        }
        for (auto i : live) {
            auto &s = states[i];
            auto &b = boards[i];
            for (int p = 0; p < 4; ++p)
                if ((!eval || p == b.measured) && s.response() != (p == s.actor()))
                    diagnostics(st, b, s, p);
        }
        pool.each(live.size(), [&](int j) {
            auto i = live[j];
            boards[i].dealer = states[i].dealer();
            boards[i].result = step(states[i], boards[i].answers);
        });
        for (auto i : live) {
            auto &b = boards[i];
            auto &r = b.result;
            auto &state = states[i];
            if (r.type == Ongoing) {
                int p = state.actor();
                if (!eval || p == b.measured) {
                    if (state.phase() == AfterCall)
                        st.committedCalls++;
                    if (state.phase() == AfterRinshan) {
                        st.committedKans++;
                        st.committedCalls += b.answers[p] == OpenKan;
                    }
                }
                continue;
            }
            st.hands++;
            for (int p = 0; p < 4; ++p) {
                if (eval && p != b.measured)
                    continue;
                st.wins += r.type == Win && ((r.winners >> p) & 1);
                st.dealins += r.loser == p;
                if (r.type == Win && (r.winners >> p & 1)) {
                    st.winValue += 100 * r.delta[p];
                    st.winPrincipal += 100 * r.scores[p].points(p == b.dealer, r.loser < 0);
                }
                st.draws += r.type == Exhaustive || r.type == Nagashi;
                if (r.type == Exhaustive || r.type == Nagashi)
                    st.ready += (r.tenpai >> p) & 1;
            }
        }
        std::erase_if(live, [&](int i) { return states[i].phase() == EndGame; });
    }
    st.play = elapsed(begin);
    if (records) {
        auto t = Clock::now();
        records->finish(states, c.ppo);
        double errors[10]{};
        double size = records->data.size();
        for (int i = 0; i < c.games; i++)
            for (int p = 0; p < 4; p++) {
                auto &v = boards[i].calibration[p];
                int rank = states[i].placement(p) - 1;
                st.cohortCE += v.ce[rank] / size;
                st.cohortBrier += v.brier[rank] / size;
                for (int k = 0; k < 10; k++)
                    errors[k] += v.confidence[k] - v.top[rank][k];
            }
        for (double d : errors)
            st.cohortECE += std::abs(d) / size;
        require(std::isfinite(st.cohortCE) && std::isfinite(st.cohortBrier) && std::isfinite(st.cohortECE),
                "invalid calibration");
        st.gae = elapsed(t);
        st.bytes = records->data.size() * sizeof(Record);
        st.reservedBytes = records->data.capacity() * sizeof(Record);
        require(records->data.size() == st.meaningful - st.frozen, "training record count mismatch");
    }
    return states;
}
void optimize(Config &c, Network &policy, const Rollout &r, Stats &stats) {
    auto begin = Clock::now();
    Workers pool(c.workers);
    auto rng = stream(c.seed, c.cycle, 0, 7);
    std::vector<uint32_t> order(r.data.size());
    std::iota(order.begin(), order.end(), 0);
    Batch b;
    std::vector<Target> labels;
    auto &sum = stats.losses;
    for (int epoch = 0; epoch < c.epochs; epoch++) {
        std::shuffle(order.begin(), order.end(), rng);
        double kl = 0;
        size_t seen = 0;
        for (size_t start = 0; start < order.size(); start += c.minibatch) {
            size_t n = std::min(size_t(c.minibatch), order.size() - start);
            checkResources();
            b.resize(n, c.arch.privileged);
            labels.resize(n);
            pool.each(n, [&](int j) {
                auto &sample = r.data[order[start + j]];
                b.fill(j, sample.state, sample.player);
                require(b.actor[j].mask == sample.mask, "reconstructed illegal mask");
                labels[j] = {sample.action, sample.rank, sample.logp, sample.advantage};
            });
            if (epoch == 0 && start == 0) {
                // The policy has not changed yet. Reconstruct old predictions
                // and report calibration on the first shuffled minibatch.
                auto old = policy.predict(b, true, c.dense);
                for (size_t j = 0; j < n; j++) {
                    const auto &rprev = r.data[order[j]];
                    double tol = policy.device == "cpu" ? 2e-4 : 2e-3;
                    require(std::abs(old[j].logp[rprev.action] - rprev.logp) < tol &&
                                std::abs(old[j].value(c.ppo) - rprev.value) < tol,
                            "old-policy reconstruction drift");
                    for (int rank = 0; rank < 4; rank++) {
                        double prob = old[j].placement[rank], target = rank + 1 == rprev.rank;
                        stats.rolloutBrier += (prob - target) * (prob - target) / n;
                        if (target)
                            stats.rolloutCE -= std::log(std::max(1e-30, prob)) / n;
                    }
                }
            }
            auto m = policy.train(b, labels, c.dense);
            sum.policy += m.policy * n;
            sum.critic += m.critic * n;
            sum.entropy += m.entropy * n;
            sum.grad += m.grad * n;
            sum.clipped += m.clipped * n;
            sum.kl += m.kl * n;
            stats.lossWeight += n;
            c.updates++;
            seen += n;
            kl += m.kl * n;
        }
        if (c.ppo.kl > 0 && kl / seen > c.ppo.kl)
            break;
    }
    require(stats.lossWeight > 0, "no optimizer steps");
    for (auto x : {&sum.policy, &sum.critic, &sum.entropy, &sum.grad, &sum.clipped, &sum.kl})
        *x /= stats.lossWeight;
    stats.train = elapsed(begin);
    c.matches += c.games;
    c.cycle++;
    c.samples += order.size();
}
} // namespace mj
