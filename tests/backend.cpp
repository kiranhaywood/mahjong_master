#include <iostream>
#include <torch/mps.h>
#include <torch/torch.h>
int main(int argc, char **) {
    torch::set_num_threads(1);
    std::cout << "LibTorch " TORCH_VERSION " MPS available " << torch::mps::is_available() << std::endl;
    if (argc > 1 && !torch::mps::is_available())
        return 2;
    torch::manual_seed(42);
    auto x = torch::randn({16, 16, 120});
    auto w = torch::randn({16, 16, 3});
    torch::Tensor ref;
    for (auto device : {torch::kCPU, torch::kMPS}) {
        if (device == torch::kMPS && !torch::mps::is_available())
            continue;
        auto param = w.to(device).clone().requires_grad_(true);
        torch::optim::Adam adam({param}, torch::optim::AdamOptions(3e-4));
        auto y = torch::conv1d(x.to(device), param, {}, 1, 16, 16);
        auto loss = torch::layer_norm(y.transpose(1, 2), {16}).relu().mean();
        loss.backward();
        auto grad = param.grad().cpu();
        if (!ref.defined())
            ref = grad;
        adam.step();
        if (device == torch::kMPS)
            torch::mps::synchronize();
        std::cout << device << " loss " << loss.item<float>() << " max grad error "
                  << (ref - grad).abs().max().item<float>() << std::endl;
        if (!grad.allclose(ref, 1e-3, 1e-5) || param.cpu().equal(w))
            return 1;
    }
}
