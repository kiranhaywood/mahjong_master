#include <chrono>
#include <cmath>
#include <iostream>
#include <mlx/mlx.h>
using namespace mlx::core;
int main(int argc, char **) {
    set_default_device(argc > 1 ? Device::gpu : Device::cpu);
    auto x = ones({16, 120, 16});
    auto w = ones({16, 3, 16});
    auto f = value_and_grad(std::function<array(const array &)>([&](const array &p) {
        auto y = conv1d(x, p, 1, 16, 16);
        return mean(square(y));
    }));
    auto run = [&]() {
        auto [v, g] = f(w);
        eval(v, g);
        return v.item<float>();
    };
    float loss = run();
    if (std::abs(loss - 1962.6667f) > .05f)
        return 1;
    auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; i++)
        run();
    std::cout
        << default_device() << " batch=16 loss=" << loss << " forward+backward ms="
        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / 50
        << '\n';
}
