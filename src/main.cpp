#include "mahjong/ai/training.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
using namespace mj;
int main(int argc, char **argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "mahjong train|profile|evaluate|benchmark [--config FILE] [--resume CHECKPOINT] "
                         "[--option value]\n"
                      << Config{}.serialize();
            return argc < 2 ? 1 : 0;
        }
        std::string mode = argv[1];
        Config cfg;
        require(argc % 2 == 0, "expected --option value pairs");
        for (int i = 2; i < argc; i += 2)
            if (std::string(argv[i]) == "--resume") {
                cfg.resume = argv[i + 1];
                std::istringstream data(Network::metadata(cfg.resume));
                cfg.read(data);
            }
        auto cycle = cfg.cycle, samples = cfg.samples, updates = cfg.updates, seed = cfg.seed;
        auto matches = cfg.matches;
        auto elapsed = cfg.elapsedSeconds;
        auto arch = cfg.arch;
        auto run = cfg.run;
        if (mode == "profile" && cfg.resume.empty()) {
            cfg.games = 4;
            cfg.epochs = 1;
            cfg.run = "runs/profile";
        }
        if (mode == "evaluate")
            cfg.games = 4;
        for (int i = 2; i < argc; i += 2) {
            std::string k = argv[i];
            require(k.starts_with("--"), "expected --option");
            if (k == "--config") {
                std::ifstream input(argv[i + 1]);
                require(bool(input), "cannot open configuration");
                cfg.read(input);
            } else
                cfg.set(k.substr(2), argv[i + 1]);
        }
        require(cycle == cfg.cycle && samples == cfg.samples && updates == cfg.updates &&
                    matches == cfg.matches && elapsed == cfg.elapsedSeconds,
                "training counters are checkpoint-owned");
        if (!cfg.resume.empty())
            require(cfg.arch == arch && seed == cfg.seed && run == cfg.run,
                    "resuming requires original architecture, training seed and run directory");
        if (cfg.seconds)
            require(mode == "train" && cfg.cadence == 1, "timed runs require train and checkpoint-every=1");
        cfg.validate();
        std::cout << "LibTorch " << Network::version() << " C++ " << __cplusplus << " device "
                  << (cfg.device == "auto" ? "cpu" : cfg.device) << " MPS available " << Network::metal()
                  << std::endl;
        if (mode == "train" || mode == "profile")
            train(cfg);
        else if (mode == "evaluate")
            evaluate(cfg);
        else if (mode == "benchmark")
            benchmark(cfg);
        else
            throw std::runtime_error("unknown mode");
    } catch (const std::exception &e) {
        std::cerr << "mahjong failed: " << e.what() << '\n';
        return 1;
    }
}
