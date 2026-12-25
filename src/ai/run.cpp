#include "mahjong/ai/training.hpp"
#include <chrono>
#ifdef __APPLE__
#include <mach/mach.h>
#include <unistd.h>
#endif
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/utsname.h>
namespace mj {
namespace fs = std::filesystem;
namespace {
using Clock = std::chrono::steady_clock;
thread_local auto deadline = Clock::time_point::max();
struct Paging {
    double swapIn = 0, swapOut = 0, compressed = 0;
};
Paging paging() {
#ifdef __APPLE__
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    auto status = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    double factor = getpagesize() / 1048576.;
    if (status == KERN_SUCCESS)
        return {vm.swapins * factor, vm.swapouts * factor, vm.compressor_page_count * factor};
#endif
    return {};
}
std::string platform(const Network &net) {
    utsname u{};
    uname(&u);
    std::ostringstream out;
    out << "# " << u.sysname << ' ' << u.release << ' ' << u.machine << " compiler " << __VERSION__
        << " LibTorch " << Network::version() << " " << net.device << " parameters " << net.size() << '\n';
    return out.str();
}
std::string summary(const Stats &st) {
    auto &m = st.losses;
    auto rate = [](double n, double t) { return t > 0 ? n / t : 0.; };
    std::ostringstream out;
    out << std::fixed << std::setprecision(5) << " hands=" << st.hands << " steps=" << st.steps
        << " forced=" << st.forced << " samples=" << st.requests[0] << " frozen=" << st.frozen
        << " rollout_bytes=" << st.bytes << " reserved_bytes=" << st.reservedBytes << " play_s=" << st.play
        << " encoding_s=" << st.encoding << " play_hanchan_per_s=" << rate(st.activePeak, st.play)
        << " steps_per_s=" << rate(st.steps, st.play)
        << " active_fraction=" << rate(st.steps, st.barriers * st.activePeak)
        << " batch_fraction=" << rate(st.meaningful, st.batchSlots)
        << " encode_per_s=" << rate(st.meaningful, st.encoding)
        << " current_per_s=" << rate(st.requests[0], st.inference[0])
        << " frozen_per_s=" << rate(st.requests[1], st.inference[1])
        << " forward_s=" << st.inference[0] + st.inference[1]
        << " mean_batch=" << rate(st.meaningful, st.batches[0] + st.batches[1]) << " gae_s=" << st.gae
        << " ppo_s=" << st.train << " optimized_per_s=" << rate(st.lossWeight, st.train)
        << " policy=" << m.policy << " cross_entropy=" << m.critic << " entropy=" << m.entropy
        << " kl=" << m.kl << " clipped=" << m.clipped << " grad_norm=" << m.grad
        << " discard=" << st.heads[0] << " self=" << st.heads[1] << " response=" << st.heads[2]
        << " initial_batch_ce=" << st.rolloutCE << " initial_batch_brier=" << st.rolloutBrier
        << " cohort_ce=" << st.cohortCE << " cohort_brier=" << st.cohortBrier
        << " top_ece10=" << st.cohortECE << " peak_MiB=" << peakMiB();
    return out.str();
}
std::vector<uint64_t> historyList(const std::string &meta) {
    std::vector<uint64_t> pool;
    std::istringstream stream(meta);
    std::string line;
    while (std::getline(stream, line))
        if (line.starts_with("#pool ")) {
            std::istringstream tokens(line.substr(6));
            uint64_t id;
            while (tokens >> id)
                pool.push_back(id);
        }
    return pool;
}
std::string panel(const std::vector<uint64_t> &pool) {
    std::ostringstream out;
    out << "#pool ";
    for (auto id : pool)
        out << id << ' ';
    out << '\n';
    return out.str();
}
fs::path historical(const fs::path &dir, uint64_t id) {
    return dir / (id ? "policy-" + std::to_string(id) + ".pt" : "initial.pt");
}
void writeLog(const fs::path &path, const std::string &data) {
    std::ofstream out(path, std::ios::app);
    out << data << '\n';
    out.flush();
    require(bool(out), "aggregate log write failed");
}
std::pair<double, double> wilson(double count, double n) {
    double p = count / n, z = 1.96, d = 1 + z * z / n, center = (p + z * z / (2 * n)) / d,
           half = z * std::sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d;
    return {center - half, center + half};
}
} // namespace
void checkResources() {
    if (deadline == Clock::time_point::max())
        return;
    require(Clock::now() < deadline, "timed budget reached, incomplete cohort discarded");
    require(peakMiB() < 2304, "peak RSS exceeded timed-run safeguard");
}
std::string diagnosticsLine(const Stats &s, bool allSeats) {
    double d = std::max<uint64_t>(1, s.hands) * (allSeats ? 4. : 1.);
    std::ostringstream o;
    o << std::fixed << std::setprecision(6) << " win_per_hand=" << s.wins / d
      << " deal_in_per_hand=" << s.dealins / d << " riichi_per_hand=" << s.riichi / d
      << " calls_selected_per_hand=" << s.calls / d << " calls_per_hand=" << s.committedCalls / d
      << " kans_per_hand=" << s.committedKans / d << " declined=" << s.missed << '/' << s.offered
      << " draw_tenpai=" << s.ready << '/' << s.draws
      << " mean_win_gain=" << s.winValue / std::max<uint64_t>(1, s.wins)
      << " mean_hand_points=" << s.winPrincipal / std::max<uint64_t>(1, s.wins) << " shanten_before_draw=";
    for (int i = 0; i < 3; i++)
        o << (i ? "," : "") << s.turnShanten[i] / std::max<uint64_t>(1, s.turnSamples[i]);
    return o.str();
}
void train(Config c) {
    auto start = Clock::now();
    struct ResetClock {
        ~ResetClock() { deadline = Clock::time_point::max(); }
    } reset;
    if (c.seconds)
        deadline = start + std::chrono::seconds(c.seconds);
    double preceding = c.elapsedSeconds, previous = 0;
    auto seconds = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
    fs::path dir = c.run;
    fs::create_directories(dir);
    auto checkpoint = dir / "latest.pt";
    Network model(c.arch, c.ppo, c.device, c.seed, c.torchThreads);
    std::vector<uint64_t> pool{0};
    std::string aggregate;
    if (!c.resume.empty()) {
        auto text = Network::metadata(c.resume);
        model.load(c.resume, true);
        pool = historyList(text);
        require(!pool.empty(), "missing historical manifest");
        if (fs::exists(checkpoint))
            require(fs::equivalent(c.resume, checkpoint), "resume from latest.pt for this run");
    } else {
        require(!fs::exists(checkpoint) && !fs::exists(historical(dir, 0)),
                "run already exists, resume latest.pt or choose another --run");
        if (c.reference.empty())
            c.reference = historical(dir, 0).string();
        auto meta = c.serialize() + platform(model) + panel(pool);
        model.save(historical(dir, 0).string(), meta, false);
        model.save(checkpoint.string(), meta, true);
    }
    writeLog(dir / "settings.log", platform(model) + c.serialize());
    std::cout << platform(model);
    for (int cycle = 0; c.seconds || cycle < c.cycles; cycle++) {
        if (c.seconds && cycle && seconds() + 1.15 * previous >= c.seconds)
            break;
        auto before = paging();
        auto begin = Clock::now();
        std::unique_ptr<Network> frozen;
        std::string opponent;
        if (c.history > 0) {
            Rng choose(c.seed + 0x625b34cbULL * (c.cycle + 1));
            auto first = choose() % 2 ? pool.size() / 2 : 0;
            auto id = pool[first + choose() % (pool.size() - first)];
            opponent = c.opponent.empty() ? historical(dir, id).string() : c.opponent;
            frozen = std::make_unique<Network>(c.arch, c.ppo, c.device, 0, c.torchThreads);
            frozen->load(opponent, false);
        }
        Stats st;
        auto old = model.parameters();
        auto steps = c.updates;
        {
            Rollout memory(c.games, size_t(c.rolloutMiB) << 20);
            play(c, model, frozen.get(), &memory, st);
            require(old == model.parameters(), "policy changed during rollout");
            optimize(c, model, memory, st);
        }
        auto current = model.parameters();
        double diff = 0;
        for (size_t i = 0; i < old.size(); i++) {
            double d = current[i] - old[i];
            diff += d * d;
        }
        require(diff > 0 && std::isfinite(diff), "no finite parameter update");
        checkResources();
        auto after = paging();
        c.elapsedSeconds = preceding + seconds();
        std::ostringstream message;
        message << "cycle=" << c.cycle << " games=" << c.games << " updates=" << c.updates - steps
                << " updates_per_s=" << (c.updates - steps) / st.train
                << " weight_change_l2=" << std::sqrt(diff)
                << " opponent=" << (opponent.empty() ? "pure" : opponent) << summary(st)
                << diagnosticsLine(st, true) << " matches=" << c.matches << " samples_total=" << c.samples
                << " elapsed_s=" << c.elapsedSeconds << " swap_in_MiB=" << after.swapIn - before.swapIn
                << " swap_out_MiB=" << after.swapOut - before.swapOut
                << " compressed_MiB=" << after.compressed;
        auto saveStart = seconds();
        aggregate = "#last " + message.str() + "\n";
        if (c.cycle % c.cadence == 0 || cycle + 1 == c.cycles) {
            pool.push_back(c.cycle);
            std::vector<fs::path> expired;
            while (pool.size() > size_t(c.retain)) {
                auto i = std::find_if(pool.begin() + 1, pool.end() - 1,
                                      [&](auto id) { return id % c.milestone != 0; });
                if (i == pool.end() - 1)
                    i = pool.begin() + 1;
                auto file = historical(dir, *i);
                if (file != fs::path(c.reference) && file != fs::path(c.opponent))
                    expired.push_back(file);
                pool.erase(i);
            }
            auto metadata = c.serialize() + platform(model) + panel(pool) + aggregate;
            model.save(historical(dir, c.cycle).string(), metadata, false);
            model.save(checkpoint.string(), metadata, true);
            for (auto &path : expired)
                fs::remove(path);
        }
        double total = std::chrono::duration<double>(Clock::now() - begin).count();
        previous = total;
        message << " checkpoint_s=" << seconds() - saveStart << " cycle_s=" << total
                << " decisions_per_s=" << st.meaningful / total;
        writeLog(dir / "training.log", message.str());
        std::cout << message.str() << std::endl;
    }
}
void evaluate(Config c) {
    require(!c.resume.empty() && !c.reference.empty() && c.games % 4 == 0,
            "evaluation requires --resume and --reference, games divisible by 4");
    Network model(c.arch, c.ppo, c.device, c.seed, c.torchThreads),
        panel(c.arch, c.ppo, c.device, 0, c.torchThreads);
    model.load(c.resume, false);
    panel.load(c.reference, false);
    Stats stats;
    auto games = play(c, model, &panel, nullptr, stats, true);
    double n = games.size(), sum = 0, sq = 0, ranks = 0, points = 0, uma = 0, count[4]{};
    constexpr int weights[] = {2, 1, 0, -3};
    for (size_t i = 0; i < games.size(); i++) {
        int seat = i % 4, rank = games[i].placement(seat);
        int reward = weights[rank - 1];
        sum += reward;
        sq += reward * reward;
        ranks += rank;
        count[rank - 1]++;
        points += games[i].scores[seat] * 100;
        uma += adjusted(games[i], seat) / 10.;
    }
    double ci = 1.96 * std::sqrt(std::max(0., sq - sum * sum / n) / (n - 1) / n);
    std::ostringstream line;
    line << "candidate=" << c.resume << " cycle=" << c.cycle << " reference=" << c.reference
         << " games=" << n << " seed=" << c.evalSeed << " policy=" << (c.sample ? "sample" : "greedy")
         << " reward=" << sum / n << " CI95=[" << sum / n - ci << ',' << sum / n + ci
         << "] mean_placement=" << ranks / n << " score=" << points / n << " adjusted=" << uma / n;
    for (int k = 0; k < 4; k++) {
        auto [lo, hi] = wilson(count[k], n);
        line << " rank" << k + 1 << '=' << count[k] / n << " [" << lo << ',' << hi << ']';
    }
    line << diagnosticsLine(stats, false) << " elapsed_s=" << stats.play
         << " entropy=" << stats.decisionEntropy / std::max<uint64_t>(1, stats.entropySamples);
    std::cout << line.str() << '\n';
    writeLog(fs::path(c.run) / "evaluation.log", line.str());
}
} // namespace mj
