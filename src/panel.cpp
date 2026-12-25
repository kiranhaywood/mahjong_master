#include "mahjong/ai/training.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
using namespace mj;
namespace fs = std::filesystem;

namespace {
struct Estimate {
    double mean, half;
    explicit Estimate(const std::vector<double> &values) {
        double n = values.size();
        mean = std::accumulate(values.begin(), values.end(), 0.) / n;
        double ss = 0;
        for (double y : values)
            ss += (y - mean) * (y - mean);
        half = 1.96 * std::sqrt(ss / (n * (n - 1)));
    }
};
struct Point {
    double x[3];
    Estimate reward;
};
void plot(const fs::path &path, const std::vector<Point> &data, int games) {
    std::ofstream svg(path);
    svg << R"(<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="445" viewBox="0 0 1080 445">
<rect width="1080" height="445" fill="#f5f8fa"/>
<g font-family="Helvetica, Arial, sans-serif" fill="#142d3c"><text x="40" y="42" font-size="24" font-weight="bold">Placement reward against the initial policy</text>
<text x="40" y="69" font-size="15">Greedy play · )"
        << games << R"( balanced matches per checkpoint · bars show 95% confidence intervals</text>)";
    double range = .05;
    for (auto &p : data)
        range = std::max(range, std::abs(p.reward.mean) + p.reward.half);
    range = std::ceil(range * 20) * .05;
    const char *labels[] = {"Training matches", "Training decisions", "Training minutes"};
    for (int k = 0; k < 3; k++) {
        double maximum = 1;
        for (auto &p : data)
            maximum = std::max(maximum, p.x[k]);
        auto x = [&](double a) { return 76 + k * 350 + 251 * a / maximum; };
        auto y = [&](double a) { return 218 - 109 * a / range; };
        svg << std::fixed << std::setprecision(2);
        for (int i = -2; i <= 2; i++) {
            double r = range * i * .5;
            svg << "<text font-size='12' text-anchor='end' x='" << x(0) - 13 << "' y='" << y(r) + 4 << "'>"
                << r << "</text>"
                << "<path stroke='" << (i ? "#d6e2e7" : "#7b919d") << "' d='M" << x(0) - 6 << " " << y(r)
                << "h263'/>";
        }
        svg << "<polyline fill='none' stroke='#187970' stroke-width='2' points='";
        for (auto &p : data)
            svg << x(p.x[k]) << "," << y(p.reward.mean) << " ";
        svg << "'/>";
        for (auto &p : data) {
            double u = x(p.x[k]), v = p.reward.mean, h = p.reward.half;
            svg << "<path stroke='#244e64' stroke-width='1.6' d='M" << u << " " << y(v - h) << "V"
                << y(v + h) << "m-5 0h10M" << u - 5 << " " << y(v - h)
                << "h10'/><circle r='4.5' fill='#187970' cx='" << u << "' cy='" << y(v) << "'/>";
        }
        for (int i = 0; i <= 2; i++)
            svg << "<text text-anchor='middle' font-size='13' x='" << x(maximum * i / 2) << "' y='353'>"
                << std::lround(maximum * i / 2) << "</text>";
        svg << "<text text-anchor='middle' font-weight='bold' x='" << x(maximum / 2) << "' y='384'>"
            << labels[k] << "</text>";
    }
    svg << "<text x='40' y='423' font-size='13'>Same independent evaluation seeds for each model. "
           "Intervals here are marginal. Paired differences are in the CSV.</text></g></svg>\n";
    svg.flush();
    require(bool(svg), "cannot write chart");
}
Config settings(const std::string &file) {
    Config c;
    std::istringstream in(Network::metadata(file));
    c.read(in);
    c.validate();
    return c;
}
void compare(int argc, char **argv) {
    require(argc >= 5, "usage: mahjong_panel OUT_DIR GAMES EVAL_SEED INITIAL.pt [POLICY.pt ...]");
    fs::path dir = argv[1];
    auto ref = settings(argv[4]);
    Config c = ref;
    c.set("games", argv[2]);
    c.set("eval-seed", argv[3]);
    c.torchThreads = 1;
    c.device = "cpu";
    c.sample = false;
    c.history = 0;
    c.batch = 64;
    c.workers = 2;
    c.dense = false;
    c.validate();
    require(c.games % 4 == 0 && c.evalSeed != ref.seed,
            "use independent seed and a multiple of four matches");
    fs::create_directories(dir);
    std::ofstream csv(dir / "strength.csv");
    require(bool(csv), "cannot open output file");
    csv << "cycle,matches,decisions,seconds,games,eval_seed,mean_reward,lower95,upper95,paired_delta,"
           "paired_lower95,paired_upper95,mean_rank,score";
    for (int i = 1; i <= 4; i++)
        csv << ",n" << i << ",p" << i << ",lo" << i << ",hi" << i;
    csv << ",hands,win_rate,dealin_rate,exhaustive_tenpai,riichi_rate,calls_per_hand,win_points,win_net,"
           "offers,declines,mean_entropy,play_seconds\n";
    Network opponent(ref.arch, ref.ppo, c.device, 0);
    opponent.load(argv[4], false);
    auto original = opponent.parameters();
    std::vector<double> baseline;
    std::vector<Point> data;
    for (int file = 4; file < argc; ++file) {
        auto meta = settings(argv[file]);
        require(meta.arch == ref.arch && meta.ppo.rewards == ref.ppo.rewards,
                "incompatible evaluation model");
        Network policy(meta.arch, meta.ppo, c.device, 0);
        policy.load(argv[file], false);
        auto params = policy.parameters();
        Stats s;
        auto games = play(c, policy, &opponent, nullptr, s, true);
        require(params == policy.parameters() && original == opponent.parameters() &&
                    !policy.hasOptimizer() && !opponent.hasOptimizer(),
                "frozen evaluation failed");
        double n = games.size(), rankSum = 0, score = 0;
        int counts[4]{};
        std::vector<double> rewards, paired;
        for (int i = 0; i < c.games; i++) {
            int p = i % 4, r = games[i].placement(p);
            counts[r - 1]++;
            rankSum += r;
            score += 100 * games[i].scores[p];
            constexpr int comparison[] = {2, 1, 0, -3};
            double reward = comparison[r - 1];
            rewards.push_back(reward);
            if (file == 4)
                baseline.push_back(reward);
            paired.push_back(reward - baseline[i]);
        }
        Estimate e(rewards), delta(paired);
        data.push_back({{double(meta.matches), double(meta.samples), meta.elapsedSeconds / 60}, e});
        csv << std::setprecision(10) << meta.cycle << ',' << meta.matches << ',' << meta.samples << ','
            << meta.elapsedSeconds << ',' << n << ',' << c.evalSeed;
        for (auto a : {e, delta})
            csv << ',' << a.mean << ',' << a.mean - a.half << ',' << a.mean + a.half;
        csv << ',' << rankSum / n << ',' << score / n;
        for (int count : counts) {
            double p = count / n, z = 1.96, d = 1 + z * z / n, center = (p + z * z / (2 * n)) / d,
                   half = z * std::sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d;
            csv << ',' << count << ',' << p << ',' << std::max(0., center - half) << ','
                << std::min(1., center + half);
        }
        double h = s.hands;
        csv << ',' << s.hands << ',' << s.wins / h << ',' << s.dealins / h << ',';
        if (s.draws)
            csv << double(s.ready) / s.draws;
        csv << ',' << s.riichi / h << ',' << s.committedCalls / h << ',';
        if (s.wins)
            csv << s.winPrincipal / s.wins;
        csv << ',';
        if (s.wins)
            csv << s.winValue / s.wins;
        csv << ',' << s.offered << ',' << s.missed << ','
            << s.decisionEntropy / std::max<uint64_t>(1, s.entropySamples) << ',' << s.play << std::endl;
        require(bool(csv), "failed to write results");
        plot(dir / "strength.svg", data, c.games);
        std::cout << "model=" << argv[file] << " games=" << n << " reward=" << e.mean << " +/- " << e.half
                  << " paired=" << delta.mean << " +/- " << delta.half << " play_s=" << s.play
                  << diagnosticsLine(s, false) << std::endl;
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        compare(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
