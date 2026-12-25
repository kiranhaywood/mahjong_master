#include "mahjong/ai/training.hpp"
#include <cmath>
#include <iomanip>
#include <sstream>
namespace mj {
namespace {
template <class F> void fields(auto &c, F f) {
    f("seed", c.seed);
    f("eval-seed", c.evalSeed);
    f("cycle", c.cycle);
    f("matches", c.matches);
    f("elapsed", c.elapsedSeconds);
    f("dense", c.dense);
    f("samples", c.samples);
    f("updates", c.updates);
    f("games", c.games);
    f("workers", c.workers);
    f("batch", c.batch);
    f("minibatch", c.minibatch);
    f("epochs", c.epochs);
    f("threads", c.torchThreads);
    f("cycles", c.cycles);
    f("rollout-mib", c.rolloutMiB);
    f("history", c.history);
    f("frozen-seats", c.seats);
    f("retain", c.retain);
    f("checkpoint-every", c.cadence);
    f("milestone", c.milestone);
    f("sample", c.sample);
    f("device", c.device);
    f("run", c.run);
    f("opponent", c.opponent);
    f("reference", c.reference);
    auto &a = c.arch;
    f("tile", a.d);
    f("blocks", a.blocks);
    f("temporal", a.t);
    f("match-width", a.w);
    f("fusion", a.g);
    f("head", a.a);
    f("groups", a.groups);
    f("privileged", a.privileged);
    auto &p = c.ppo;
    f("lr", p.rate);
    f("beta1", p.beta1);
    f("beta2", p.beta2);
    f("adam-eps", p.eps);
    f("clip", p.clip);
    f("critic", p.critic);
    f("entropy", p.entropy);
    f("grad-norm", p.norm);
    f("lambda", p.lambda);
    f("kl", p.kl);
    for (int i = 0; i < 4; i++)
        f("reward" + std::to_string(i + 1), p.rewards[i]);
}
} // namespace
std::string Config::serialize() const {
    std::ostringstream s;
    s << std::setprecision(17) << "schema=1\n";
    fields(*this, [&](auto key, auto &v) { s << key << '=' << v << '\n'; });
    return s.str();
}
void Config::set(std::string key, std::string val) {
    if (key == "seconds") {
        std::istringstream in(val);
        require(bool(in >> seconds) && in.eof() && seconds >= 0 && seconds <= 3000, "seconds out of range");
        return;
    }
    if (key == "schema") {
        require(val == "1", "unknown config schema");
        return;
    }
    if (key == "resume") {
        resume = val;
        return;
    }
    if (key == "cohort")
        key = "games";
    if (key == "network") {
        int scale = val == "small" ? 1 : val == "medium" ? 2 : val == "large" ? 4 : 0;
        require(scale, "unknown network preset");
        arch = {32 * scale, 2 * scale, 16 * scale, 64 * scale, 128 * scale, 32 * scale, 4, arch.privileged};
        return;
    }
    bool found = false;
    fields(*this, [&](auto k, auto &v) {
        if (key != k)
            return;
        found = true;
        using V = std::remove_cvref_t<decltype(v)>;
        if constexpr (std::is_same_v<V, std::string>)
            v = val;
        else if constexpr (std::is_same_v<V, bool>) {
            require(val == "true" || val == "false" || val == "1" || val == "0", "boolean must be 0 or 1");
            v = val == "true" || val == "1";
        } else {
            std::istringstream in(val);
            if constexpr (std::is_unsigned_v<V>)
                require(!val.starts_with('-'), "negative seed");
            require(bool(in >> v) && in.eof() && std::isfinite(double(v)), "invalid numeric option");
        }
    });
    if (!found)
        throw std::runtime_error("unknown option " + key);
}
void Config::read(std::istream &input) {
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        auto pos = line.find('=');
        require(pos != line.npos, "expected key=value");
        set(line.substr(0, pos), line.substr(pos + 1));
    }
}
void Config::validate() const {
    require(games > 0 && games <= 16384 && batch > 0 && minibatch > 0 && epochs > 0 && cycles > 0 &&
                workers > 0 && workers <= 32 && torchThreads > 0 && torchThreads <= 8,
            "invalid counts");
    require(history >= 0 && history <= 1 && seats >= 1 && seats <= 3 && retain >= 2 && cadence > 0 &&
                milestone > 0,
            "historical/checkpoint settings");
    require(!run.empty() && (device == "cpu" || device == "auto" || device == "mps"), "run or device");
    auto [d, b, t, w, g, a, n, priv] = arch;
    require(n > 0 && d >= 4 && d <= 256 && d % n == 0 && b > 0 && b <= 16 && b % 2 == 0 && t >= 2 &&
                t <= 128 && w >= 4 && w <= 512 && g >= 4 && g <= 1024 && a >= 4 && a <= 256,
            "network dimensions");
    require(rolloutMiB >= 1 && rolloutMiB <= 1536 && batch <= 2048 && minibatch <= 1024,
            "memory or batch limit");
    double workspace = (rolloutMiB + 96) + .014 * games + (.48 + .115 * t + .009 * d * b) * minibatch +
                       (.19 + .009 * t) * batch;
    require(workspace < 3072, "estimated training workspace exceeds 3 GiB, reduce batches");
    require(!(dense && (batch > 512 || minibatch > 512)), "dense scoring exceeds batch cap");
    auto &p = ppo;
    require(p.rate > 0 && p.eps > 0 && p.beta1 >= 0 && p.beta1 < 1 && p.beta2 >= 0 && p.beta2 < 1 &&
                p.clip > 0 && p.clip < 1 && p.critic >= 0 && p.entropy >= 0 && p.norm > 0 &&
                p.lambda >= 0 && p.lambda <= 1 && p.kl >= 0,
            "PPO options");
}
} // namespace mj
