#include "mahjong/ai/network.hpp"
#include <cmath>
#include <filesystem>
#include <numeric>
#include <sstream>
#include <torch/mps.h>
#include <torch/torch.h>
namespace mj {
namespace nn = torch::nn;
using T = torch::Tensor;
using Seq = nn::Sequential;
// MPS in LibTorch 2.8 lacks native_group_norm_backward. A layer over
// (channels per group * ranks) has the identical biased variance.
struct TileNorm : nn::Module {
    int groups;
    T weight, bias;
    TileNorm(int n, int channels) : groups(n) {
        weight = register_parameter("weight", torch::ones({channels}));
        bias = register_parameter("bias", torch::zeros({channels}));
    }
    T forward(T x) {
        if (!x.is_mps())
            return torch::group_norm(x, groups, weight, bias);
        auto grouped = x.reshape({x.size(0), groups, -1});
        auto z = torch::layer_norm(grouped, {grouped.size(2)}).reshape_as(x);
        return z * weight.view({1, -1, 1}) + bias.view({1, -1, 1});
    }
};
namespace {
nn::Linear linear(int in, int out, bool final = false, bool bias = true) {
    auto fc = nn::Linear(nn::LinearOptions(in, out).bias(bias));
    torch::NoGradGuard no;
    fc->weight.normal_(0, final ? .01 : std::sqrt(2. / in));
    if (bias)
        fc->bias.zero_();
    return fc;
}
nn::LayerNorm ln(int width) {
    return nn::LayerNorm(nn::LayerNormOptions({width}));
}
Seq block(int in, int out) {
    return Seq(linear(in, out, false, false), ln(out), nn::ReLU());
}
nn::Conv1d conv(int in, int out, int dilation = 1) {
    auto k = nn::Conv1d(nn::Conv1dOptions(in, out, 3).padding(dilation).dilation(dilation).bias(false));
    torch::NoGradGuard no;
    k->weight.normal_(0, std::sqrt(2. / (3 * in)));
    return k;
}
// Map each 3-tap window to one row of a matrix. Padding and slicing
// are confined to one suit or one temporal stream.
T windowLinear(const T &z, const T &weight, int stride) {
    auto length = z.size(1);
    auto pad = torch::constant_pad_nd(z, {0, 0, stride, stride}, 0);
    auto taps = torch::cat({pad.slice(1, 0, length), z, pad.slice(1, 2 * stride)}, 2);
    return torch::linear(taps, weight.transpose(1, 2).flatten(1));
}
struct RankConv : nn::Conv1dImpl {
    RankConv(int in, int out) : nn::Conv1dImpl(nn::Conv1dOptions(in, out, 3).padding(1).bias(false)) {
        torch::NoGradGuard no;
        weight.normal_(0, std::sqrt(2. / (3 * in)));
    }
    T forward(T x) {
        if (!x.is_cpu() || std::getenv("MJ_NATIVE_RANK"))
            return nn::Conv1dImpl::forward(x);
        return windowLinear(x.transpose(1, 2), weight, 1).transpose(1, 2).contiguous();
    }
};
struct Temporal : nn::Module {
    nn::Linear proj{nullptr};
    std::vector<nn::Conv1d> kernels;
    std::vector<nn::LayerNorm> norms;
    Seq summary{nullptr};
    explicit Temporal(int t) {
        proj = register_module("projection", linear(48, t));
        for (int i = 0; i < 5; i++) {
            kernels.push_back(register_module("dilated" + std::to_string(i), conv(t, t, 1 << i)));
            norms.push_back(register_module("norm" + std::to_string(i), ln(t)));
        }
        summary = register_module("summary", block(3 * t, 2 * t));
    }
    T forward(T x) {
        auto valid = x.slice(-1, 44, 45);
        auto z = proj->forward(x) * valid;
        for (int i = 0; i < 5; i++) {
            if (z.is_cpu() && !std::getenv("MJ_NATIVE_TEMPORAL")) {
                z = windowLinear(z, kernels[i]->weight, 1 << i);
            } else
                z = kernels[i]->forward(z.transpose(1, 2)).transpose(1, 2);
            z = norms[i]->forward(z).relu() * valid;
        }
        auto len = valid.sum(1);
        auto last =
            valid * (1 - torch::cat({valid.slice(1, 1), torch::zeros_like(valid.slice(1, 0, 1))}, 1));
        auto pool = torch::cat({z.sum(1) / len.clamp_min(1), std::get<0>(z.max(1)), (z * last).sum(1)}, 1);
        return summary->forward(pool) * len.gt(0);
    }
};
struct Row {
    int64_t batch, id, local[3];
    float feat[35];
};
struct Inputs {
    T x, h, m, hidden, status;
    std::vector<Row> rows[3];
    int64_t n;
    torch::Device device;
    Inputs(const Batch &b, torch::Device dev, bool priv, bool dense) : n(b.actor.size()), device(dev) {
        require(n > 0 && (!priv || b.hidden.size() == size_t(n)), "batch shape");
        // Strided CPU views avoid staging an additional batch of full records.
        const auto &a = b.actor.front();
        constexpr int64_t stride = sizeof(ActorInput) / sizeof(float);
        auto view = [&](const float *ptr, int64_t width, int64_t step) {
            return torch::from_blob(const_cast<float *>(ptr), {n, width}, {step, 1}, torch::kFloat32)
                .contiguous()
                .to(device);
        };
        x = view(&a.x[0][0], 96 * 34, stride).view({n, 96, 34});
        m = view(a.match, 124, stride);
        int64_t len = 1;
        for (auto &f : b.actor) {
            require(unsigned(f.length) <= 120, "invalid history length");
            len = std::max<int64_t>(len, f.length);
        }
        if (dev.is_mps())
            len = ((len + 23) / 24) * 24;
        h = torch::from_blob(const_cast<float *>(&a.history[0][0][0]), {n, 4, len, 48},
                             {stride, 120 * 48, 48, 1}, torch::kFloat32)
                .contiguous()
                .to(device);
        if (priv) {
            int64_t step = sizeof(Privileged) / 4;
            hidden = view(&b.hidden[0].x[0][0], 13 * 34, step).view({n, 13, 34});
            status = view(b.hidden[0].scalars, 12, step);
        }
        rows[0].reserve(n * (dense ? 38 : 12));
        rows[1].reserve(n * (dense ? 108 : 1));
        rows[2].reserve(n * (dense ? 11 : 2));
        for (int64_t i = 0; i < n; i++) {
            auto &sample = b.actor[i];
            require(sample.mask.size() && !(sample.mask.bits[2] >> 29), "invalid inference mask");
            auto add = [&](int j) {
                bool base = j < 38 && !sample.mask.has(j) && sample.mask.has(j + 38);
                int source = base ? j + 38 : j;
                Row r{};
                r.batch = i;
                r.id = i * 157 + j;
                for (int k = 0; k < 3; k++) {
                    r.local[k] = i * 35 + sample.indices[source][k];
                    r.feat[k] = sample.indices[source][k] != 0;
                }
                std::copy_n(sample.candidate[source], 32, r.feat + 3);
                if (base) {
                    r.feat[5 + (j == 37)] = 0;
                    r.feat[3 + (j == 37)] = 1;
                }
                rows[j < 38 ? 0 : j < 146 ? 1 : 2].push_back(r);
            };
            if (dense)
                for (int j = 0; j < 157; j++)
                    add(j);
            else
                sample.mask.each([&](int j) {
                    add(j);
                    if (j >= 38 && j < 76 && !sample.mask.has(j - 38))
                        add(j - 38);
                });
        }
    }
};
struct Model : nn::Module {
    Architecture cfg;
    Seq stem{nullptr}, honors{nullptr}, exchange{nullptr}, honExchange{nullptr}, tileGlobal{nullptr},
        historyGlobal{nullptr}, local{nullptr}, match{nullptr}, fusion{nullptr}, critic{nullptr},
        hidden{nullptr};
    nn::Linear suits{nullptr}, hon{nullptr}, privSuit{nullptr}, privHon{nullptr};
    std::shared_ptr<Temporal> th, tn;
    std::vector<Seq> residual, heads;
    explicit Model(Architecture cfg) : cfg(cfg) {
        auto [d, b, t, w, g, a, groups, priv] = cfg;
        require(groups > 0 && d > 0 && d % groups == 0 && b >= 2 && b % 2 == 0 && t > 0 && w > 0 && g > 0 &&
                    a > 0,
                "invalid network dimensions");
        auto gn = [&]() { return std::make_shared<TileNorm>(groups, d); };
        auto rank = [&](int in) { return std::make_shared<RankConv>(in, d); };
        stem = register_module("stem", Seq(rank(96), gn(), nn::ReLU()));
        for (int i = 0; i < b; i++)
            residual.push_back(
                register_module("res" + std::to_string(i), Seq(rank(d), gn(), nn::ReLU(), rank(d), gn())));
        honors = register_module("honors", Seq(linear(96, d, false, false), ln(d), nn::ReLU(),
                                               linear(d, d, false, false), ln(d), nn::ReLU()));
        exchange = register_module("exchange", block(5 * d, d));
        honExchange = register_module("hon_exchange", block(3 * d, d));
        suits = register_module("suits", linear(9 * d, w));
        hon = register_module("hon", linear(7 * d, w));
        tileGlobal = register_module("tile", block(2 * w, 2 * w));
        tn = register_module("temporal", std::make_shared<Temporal>(t));
        th = register_module("temporal_hon", std::make_shared<Temporal>(t));
        historyGlobal = register_module("history", block(4 * t, w));
        local = register_module("local", block(d + 2 * t, d));
        match = register_module("match", Seq(linear(124, w, false, false), ln(w), nn::ReLU(),
                                             linear(w, w, false, false), ln(w), nn::ReLU()));
        fusion = register_module("fusion", Seq(linear(4 * w, g, false, false), ln(g), nn::ReLU(),
                                               linear(g, g, false, false), ln(g), nn::ReLU()));
        for (int i = 0; i < 3; i++)
            heads.push_back(
                register_module("head" + std::to_string(i),
                                Seq(linear(g + 3 * d + 35, a), nn::ReLU(), linear(a, 1, true))));
        if (priv) {
            privSuit = register_module("priv_suit", linear(13 * 9, w));
            privHon = register_module("priv_hon", linear(13 * 7, w));
            hidden = register_module("priv_fuse", block(2 * w + 12, w));
        }
        critic = register_module("critic", Seq(linear(g + priv * w, w), nn::ReLU(), linear(w, a),
                                               nn::ReLU(), linear(a, 4, true)));
    }
    std::pair<T, T> trunk(const Inputs &b) {
        auto [d, blocks, t, w, g, a, groups, priv] = cfg;
        auto n = b.n;
        auto f = stem->forward(
            b.x.slice(2, 0, 27).reshape({n, 96, 3, 9}).transpose(1, 2).reshape({n * 3, 96, 9}));
        auto y = honors->forward(b.x.slice(2, 27).transpose(1, 2));
        for (int i = 0; i < blocks; i++) {
            if (i == blocks / 2) {
                auto u = f.reshape({n, 3, d, 9}).transpose(2, 3);
                auto same = u.mean(1, true), suit = u.mean(2, true), global = suit.mean(1, true),
                     hm = y.mean(1, true);
                auto joined = torch::cat({u, same.expand_as(u), suit.expand_as(u), global.expand_as(u),
                                          hm.unsqueeze(1).expand_as(u)},
                                         3);
                f = (u + exchange->forward(joined)).transpose(2, 3).reshape({n * 3, d, 9});
                y = y + honExchange->forward(
                            torch::cat({y, hm.expand_as(y), global.squeeze(1).expand_as(y)}, 2));
            }
            f = (f + residual[i]->forward(f)).relu();
        }
        auto tile = tileGlobal->forward(torch::cat(
            {suits->forward(f.flatten(1)).reshape({n, 3, w}).mean(1), hon->forward(y.flatten(1))}, 1));
        auto h = tn->forward(b.h.slice(1, 0, 3).reshape({3 * n, -1, 48})).reshape({n, 3, 2 * t});
        auto z = th->forward(b.h.select(1, 3));
        auto history = historyGlobal->forward(torch::cat({h.mean(1), z}, 1));
        auto matchVec = match->forward(b.m);
        auto context = fusion->forward(torch::cat({tile, history, matchVec}, 1));
        auto locals = torch::cat({f.transpose(1, 2).reshape({n, 27, d}), y}, 1);
        auto streams = torch::cat({h.unsqueeze(2).expand({n, 3, 9, 2 * t}).reshape({n, 27, 2 * t}),
                                   z.unsqueeze(1).expand({n, 7, 2 * t})},
                                  1);
        return {context, local->forward(torch::cat({locals, streams}, 2))};
    }
    std::pair<T, T> forward(const Inputs &b, bool useCritic) {
        auto [context, f] = trunk(b);
        auto n = b.n;
        auto padded = torch::cat({torch::zeros_like(f.slice(1, 0, 1)), f}, 1).flatten(0, 1);
        auto scores = torch::zeros({n * 157}, f.options());
        for (int head = 0; head < 3; head++) {
            auto &rows = b.rows[head];
            int64_t len = rows.size();
            if (!len)
                continue;
            auto ids = torch::from_blob(const_cast<int64_t *>(&rows[0].batch), {len, 5},
                                        {int64_t(sizeof(Row) / 8), 1}, torch::kInt64)
                           .contiguous()
                           .to(b.device);
            auto desc = torch::from_blob(const_cast<float *>(rows[0].feat), {len, 35},
                                         {int64_t(sizeof(Row) / 4), 1}, torch::kFloat32)
                            .contiguous()
                            .to(b.device);
            auto tiles =
                padded.index_select(0, ids.slice(1, 2).contiguous().reshape({-1})).reshape({len, -1});
            auto features =
                torch::cat({context.index_select(0, ids.select(1, 0).contiguous()), tiles, desc}, 1);
            auto values = heads[head]->forward(features).reshape({len});
            scores = scores.index_copy(0, ids.select(1, 1).contiguous(), values);
        }
        scores = scores.view({n, 157});
        auto d = scores.slice(1, 0, 38);
        auto logits = torch::cat({d, d + scores.slice(1, 38, 76), scores.slice(1, 76)}, 1);
        T placement;
        if (useCritic) {
            if (cfg.privileged) {
                auto a = privSuit
                             ->forward(
                                 b.hidden.slice(2, 0, 27).reshape({n, 13, 3, 9}).transpose(1, 2).flatten(2))
                             .relu()
                             .mean(1);
                auto y = privHon->forward(b.hidden.slice(2, 27).flatten(1)).relu();
                auto v = hidden->forward(torch::cat({a, y, b.status}, 1));
                context = torch::cat({context, v}, 1);
            }
            placement = critic->forward(context);
        }
        return {logits, placement};
    }
};
T maskOf(const Batch &b, torch::Device dev) {
    auto m = torch::zeros({int64_t(b.actor.size()), 157}, torch::kBool);
    auto dst = m.data_ptr<bool>();
    for (auto &a : b.actor) {
        a.mask.each([&](int i) { dst[i] = true; });
        dst += 157;
    }
    return m.to(dev);
}
} // namespace
struct Network::Impl {
    torch::Device dev;
    Model model;
    PPO ppo;
    std::unique_ptr<torch::optim::Adam> adam;
    Impl(Architecture arch, PPO pp, const std::string &device) : dev(device), model(arch), ppo(pp) {
        model.to(dev);
    }
    void enableTraining() {
        if (!adam)
            adam = std::make_unique<torch::optim::Adam>(
                model.parameters(),
                torch::optim::AdamOptions(ppo.rate).eps(ppo.eps).betas({ppo.beta1, ppo.beta2}));
    }
};
Network::Network(Architecture a, PPO p, std::string requested, uint64_t seed, int threads)
    : arch(a), device(requested == "auto" ? "cpu" : requested) {
    require(threads > 0 && (device == "cpu" || (device == "mps" && metal())),
            "device unavailable or invalid thread count");
    if (device == "mps") {
        auto fallback = std::getenv("PYTORCH_ENABLE_MPS_FALLBACK");
        require(!fallback || std::string(fallback) == "0", "disable MPS CPU fallback");
    }
    torch::set_num_threads(threads);
    torch::manual_seed(seed);
    impl = std::make_unique<Impl>(a, p, device);
}
Network::~Network() = default;
Network::Network(Network &&) noexcept = default;
bool Network::metal() {
    return torch::mps::is_available();
}
std::string Network::version() {
    return TORCH_VERSION;
}
void Batch::fill(size_t i, const GameState &s, int p) {
    encode(ObservableView(s, p), actor[i]);
    if (!hidden.empty())
        privileged(s, p, hidden[i]);
}
float Prediction::value(const PPO &p) const {
    return std::inner_product(placement, placement + 4, p.rewards.begin(), 0.f);
}
int Prediction::choose(const PolicyMask &mask, Rng &rng, bool greedy) const {
    int chosen = -1, last = -1;
    float top = -INFINITY;
    double u = greedy ? 0 : std::generate_canonical<double, 53>(rng);
    mask.each([&](int i) {
        require(std::isfinite(logp[i]), "nonfinite legal log probability");
        if (greedy) {
            if (logp[i] > top) {
                top = logp[i];
                chosen = i;
            }
        } else if (chosen < 0) {
            u -= std::exp(double(logp[i]));
            if (u <= 0)
                chosen = i;
        }
        last = i;
    });
    if (chosen < 0 && !greedy && u < 1e-5)
        chosen = last;
    require(mask.has(chosen), "invalid categorical draw");
    return chosen;
}
bool Network::hasOptimizer() const {
    return bool(impl->adam);
}
std::vector<Prediction> Network::predict(const Batch &b, bool critic, bool dense,
                                         std::vector<Logits> *inspect) {
    torch::InferenceMode no;
    Inputs inputs(b, impl->dev, critic && arch.privileged, dense);
    auto [raw, v] = impl->model.forward(inputs, critic);
    auto logp = raw.masked_fill(~maskOf(b, impl->dev), -INFINITY).log_softmax(1).cpu().contiguous();
    if (inspect) {
        auto host = raw.cpu().contiguous();
        inspect->resize(b.actor.size());
        for (size_t i = 0; i < inspect->size(); ++i)
            std::copy_n(host.data_ptr<float>() + 157 * i, 157, (*inspect)[i].begin());
    }
    if (critic)
        v = v.softmax(1).cpu().contiguous();
    std::vector<Prediction> result(b.actor.size());
    for (size_t i = 0; i < result.size(); i++) {
        auto &r = result[i];
        std::copy_n(logp.data_ptr<float>() + 157 * i, 157, r.logp);
        b.actor[i].mask.each([&](int j) { require(std::isfinite(r.logp[j]), "nonfinite network output"); });
        if (critic) {
            std::copy_n(v.data_ptr<float>() + 4 * i, 4, r.placement);
            for (float x : r.placement)
                require(std::isfinite(x), "nonfinite critic output");
        }
    }
    return result;
}
Metrics Network::train(const Batch &b, std::span<const Target> labels, bool dense) {
    auto &[dev, model, pp, adam] = *impl;
    int64_t n = labels.size();
    require(n == int64_t(b.actor.size()) && n > 0, "target count");
    std::vector<int64_t> ids, ranks;
    std::vector<float> old, adv;
    for (auto [action, rank, logp, a] : labels) {
        require(rank >= 1 && rank <= 4 && b.actor[ids.size()].mask.has(action), "invalid training sample");
        ids.push_back(action);
        ranks.push_back(rank - 1);
        old.push_back(logp);
        adv.push_back(a);
    }
    impl->enableTraining();
    adam->zero_grad();
    Inputs inputs(b, dev, arch.privileged, dense);
    auto [z, v] = model.forward(inputs, true);
    auto mask = maskOf(b, dev);
    auto all = z.masked_fill(~mask, -INFINITY).log_softmax(1);
    auto delta =
        all.gather(1, torch::tensor(ids).to(dev).view({n, 1})).view({n}) - torch::tensor(old).to(dev);
    auto rho = delta.exp(), advantages = torch::tensor(adv).to(dev);
    auto policy =
        -torch::minimum(rho * advantages, rho.clamp(1 - pp.clip, 1 + pp.clip) * advantages).mean();
    auto critic = torch::cross_entropy_loss(v, torch::tensor(ranks).to(dev));
    auto entropy = -(all.exp() * all.masked_fill(~mask, 0)).sum(1).mean();
    auto kl = (rho - 1 - delta).mean(), clipped = (rho - 1).abs().gt(pp.clip).to(torch::kFloat32).mean();
    auto loss = policy + pp.critic * critic - pp.entropy * entropy;
    require(std::isfinite(loss.item<float>()), "nonfinite PPO loss");
    loss.backward();
    double norm = nn::utils::clip_grad_norm_(model.parameters(), pp.norm, 2., true);
    Metrics stats{policy.item<float>(), critic.item<float>(),  entropy.item<float>(),
                  kl.item<float>(),     clipped.item<float>(), norm};
    require(std::isfinite(stats.kl) && std::isfinite(norm), "nonfinite PPO gradient or KL");
    adam->step();
    return stats;
}
size_t Network::size() const {
    size_t n = 0;
    for (auto &t : impl->model.parameters())
        n += t.numel();
    return n;
}
std::vector<float> Network::gradients() const {
    torch::NoGradGuard no;
    std::vector<float> out;
    out.reserve(size());
    for (auto &t : impl->model.parameters()) {
        if (!t.grad().defined())
            out.resize(out.size() + t.numel());
        else {
            auto g = t.grad().cpu().contiguous();
            auto f = g.data_ptr<float>();
            out.insert(out.end(), f, f + g.numel());
        }
    }
    return out;
}
std::vector<float> Network::parameters() const {
    torch::NoGradGuard no;
    std::vector<float> dst;
    dst.reserve(size());
    for (auto &t : impl->model.parameters()) {
        auto a = t.cpu().contiguous();
        auto f = a.data_ptr<float>();
        dst.insert(dst.end(), f, f + a.numel());
    }
    return dst;
}
namespace {
std::string signature(Architecture a) {
    std::ostringstream out;
    out << "mj-engine1-obs1-action1-model1 " << a.d << ' ' << a.blocks << ' ' << a.t << ' ' << a.w << ' '
        << a.g << ' ' << a.a << ' ' << a.groups << ' ' << a.privileged;
    return out.str();
}
std::string readString(torch::serialize::InputArchive &ar, const char *key) {
    c10::IValue x;
    ar.read(key, x);
    return x.toStringRef();
}
} // namespace
void Network::save(const std::string &file, const std::string &metadata, bool optimizer) const {
    for (float f : parameters())
        require(std::isfinite(f), "invalid checkpoint parameters");
    torch::serialize::OutputArchive ar, weights, opt;
    ar.write("schema", c10::IValue(signature(arch)));
    ar.write("metadata", c10::IValue(metadata));
    impl->model.save(weights);
    ar.write("weights", weights);
    if (optimizer) {
        impl->enableTraining();
        impl->adam->save(opt);
        ar.write("optimizer", opt);
    }
    std::string tmp = file + ".tmp";
    ar.save_to(tmp);
    Network check(arch, impl->ppo, "cpu", 0, torch::get_num_threads());
    check.load(tmp, optimizer);
    require(check.parameters() == parameters() && Network::metadata(tmp) == metadata,
            "checkpoint validation");
    std::filesystem::rename(tmp, file);
}
std::string Network::metadata(const std::string &file) {
    torch::serialize::InputArchive ar;
    ar.load_from(file, torch::kCPU);
    return readString(ar, "metadata");
}
void Network::load(const std::string &file, bool optimizer) {
    torch::serialize::InputArchive ar, weights, opt;
    ar.load_from(file, impl->dev);
    require(readString(ar, "schema") == signature(arch), "incompatible checkpoint schema or architecture");
    ar.read("weights", weights);
    impl->model.load(weights);
    for (float v : parameters())
        require(std::isfinite(v), "checkpoint contains nonfinite parameters");
    if (optimizer) {
        ar.read("optimizer", opt);
        impl->enableTraining();
        impl->adam->load(opt);
    }
}
} // namespace mj
