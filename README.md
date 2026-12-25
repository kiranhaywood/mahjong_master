# Mahjong Master

Native four-player Riichi Mahjong research project for Apple Silicon. See PROGRESS.md for verified scope. The two design contracts are preserved in docs.

## Local build on the target Mac

Install Apple command line tools with `xcode-select --install` if needed. From the repository root the following downloads supply the native build tools and C++ headers and libraries. No Python is involved.

```sh
mkdir -p .deps/cmake
curl -fLsS -o .deps/cmake.tar.gz https://github.com/Kitware/CMake/releases/download/v3.31.8/cmake-3.31.8-macos-universal.tar.gz
curl -fLsS -o .deps/torch.zip https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.8.0.zip
echo "d1449f969c54d5c00886d5b643340d493dfb3c81cb39ee29b35453395c11ebf7  .deps/cmake.tar.gz" | shasum -a 256 -c -
echo "be0642231d2008c7b90071fc0898d82a0c002d47f38350ebf3ed779fc01972d7  .deps/torch.zip" | shasum -a 256 -c -
tar -xzf .deps/cmake.tar.gz -C .deps/cmake --strip-components 1
unzip -q .deps/torch.zip -d .deps
```

Set these paths again in each new terminal. The LibTorch binary refers to an absolute Homebrew path for OpenMP. Its own lib directory contains the runtime.

```sh
export PATH="$PWD/.deps/cmake/CMake.app/Contents/bin:$PATH"
export DYLD_LIBRARY_PATH="$PWD/.deps/libtorch/lib" OMP_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
build/backend_probe mps
```

An engine-only build uses `-DMJ_AI=OFF`. Use `-DMJ_SANITIZE=ON` for address and undefined behavior checks.

The local working tree used for verification already has these tools in `.deps`. For a fresh checkout use the download steps above. In VS Code use the integrated terminal in the repository root. A selected GPU must be visible to the process. The CPU tests run inside the Codex sandbox, while Metal checks require an ordinary macOS terminal. The optional command `build/test_network mps` compares the full model, gradients, an Adam update and reload on both devices. It creates temporary test weights in the working directory.

### Sanitizers and engine-only testing

```sh
cmake -S . -B build-san -DMJ_AI=OFF -DMJ_SANITIZE=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-san -j2
ctest --test-dir build-san --output-on-failure

cmake -S . -B build-fullsan -DMJ_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG="-O1 -gline-tables-only"
cmake --build build-fullsan -j2
ctest --test-dir build-fullsan --output-on-failure
```

The sanitizer flags instrument project code. The precompiled numerical library remains a release binary.

## Run a small end-to-end experiment

The following commands use a new run directory. Start with a fresh name if one already contains a checkpoint. Each train or profile invocation stops after the requested number of complete cohorts.

```sh
build/mahjong train --config configs/smoke.cfg --run runs/example
build/mahjong train --resume runs/example/latest.pt --cycles 1
build/mahjong evaluate --resume runs/example/latest.pt --reference runs/example/initial.pt --games 4 --eval-seed 910420
```

The smoke config uses four full matches, two simulator workers, one CPU tensor thread, one training epoch and an observable critic. Set `--privileged 1` when creating a separate run to add hidden inputs exclusively to the critic. The actor always uses only its own concealed tiles, public information and observable features. Training always samples the joint legal softmax. Evaluation is greedy unless `--sample 1` is specified.

For an explicit historical self-play test after creating the run above, use a frozen checkpoint produced by this program.

```sh
build/mahjong train --resume runs/example/latest.pt --cycles 1 --history 1 --opponent runs/example/initial.pt --frozen-seats 1
```

The experimental historical mixture uses `--history 0.2` and one frozen seat. The fraction times the cohort is rounded to a whole number of games. Two frozen seats are supported. Omit the opponent when first enabling history to select one snapshot from the pool each cycle. To clear a saved explicit opponent use `--opponent ""`. Keep history at zero for a fresh pure run. Historical seats never contribute PPO samples.

### Configuration and checkpoints

Use `build/mahjong --help` to list settings. Config files are one key=value per line, with # comments on separate lines. Options are applied in order after the resume metadata. Counters come from the checkpoint. Do not change architecture, run path or training seed during resume. Use a new run for changes in the objective or architecture.

| Setting | Meaning |
|---|---|
| `--network small`, `medium`, `large` | Presets for tile width, residual depth, temporal width, match MLP, fusion and heads |
| `--tile`, `--blocks`, `--temporal`, `--match-width`, `--fusion`, `--head`, `--groups` | Widths, even tile block count and a group count dividing the tile width |
| `--games`, `--workers`, `--threads` | Complete Hanchan per cohort, simulation workers, LibTorch CPU threads |
| `--batch`, `--minibatch`, `--epochs`, `--cycles` | Maximum inference batch, PPO minibatch, passes per rollout, additional cohorts |
| `--device cpu`, `mps`, `auto` | Auto currently selects CPU. Explicit MPS fails if unavailable |
| `--reward1` through `--reward4` | Final placement rewards. Default 2, 1, 0, −3. Discount is fixed at one |
| `--lr`, `--beta1`, `--beta2`, `--adam-eps`, `--grad-norm` | Adam and global gradient clipping |
| `--clip`, `--critic`, `--entropy`, `--lambda`, `--kl` | PPO clipping, critic and entropy coefficients, GAE and epoch KL stop. Zero disables KL stopping |
| `--rollout-mib` | Hard limit on record payload. A failed cohort is discarded. Resume with fewer games |
| `--checkpoint-every`, `--retain`, `--milestone` | Save cadence, history pool size including initial weights, preferential retention interval |

The larger experiment defaults in `configs/small.cfg` use 256 games, batches of 256, four simulator workers and three epochs. These are experimental settings for later runs. Start small on an 8 GB Mac, especially for larger networks. The working-set guard is an estimate. Metal driver allocations and OS memory pressure can vary.

The run directory contains a validated resumable `latest.pt`, immutable inference weights `initial.pt` and `policy-N.pt`, plus aggregate settings, training and evaluation logs. The last requested cycle always saves. Save to a temporary file, reload and compare, then rename is the checkpoint protocol. Keep the run directory together. The initial reference is retained. Copy other fixed panels to an independent ignored location such as `checkpoints/` before automatic pruning. Evaluate an inference-only file with `evaluate --resume`. Training requires a full checkpoint with Adam moments. Load only trusted project checkpoints. No partial matches, training tensors or replay logs are saved.

## Performance and evaluation

```sh
build/mahjong benchmark --games 32 --batch 64 --privileged 1 --device cpu
MJ_NATIVE_RANK=1 MJ_NATIVE_TEMPORAL=1 build/mahjong benchmark --games 32 --batch 64 --privileged 1
build/mahjong profile --config configs/smoke.cfg --run runs/profile-example --privileged 1
build/mahjong benchmark --games 32 --batch 64 --privileged 1 --device mps
```

Benchmark times random legal matches, mathematical kernels, legal actions, encoding, and warmed batched inference on sampled decision phases. Only nonforced phases encountered in the seed panel are measured. Component fixtures are reused. Compare with full runs. Profile performs real training with aggregate timings, cohort utilization, head counts, PPO metrics, parameter change, memory and checkpoints. RSS is the operating system process high-water mark. The Brier score and initial cross entropy use the first shuffled minibatch before any updates.

Evaluation rotates one candidate through all four starting seats against three copies of the fixed checkpoint. Use a game count divisible by four. Reuse the same held-out eval seed, mode, panel and game count to compare models. The reward metric is always [2, 1, 0, −3]. Output includes an approximate independent-match 95% mean interval and Wilson intervals for placement proportions. Rates use candidate events per hand. Selected calls can lose priority. Declines use eligible wins, draw tenpai uses exhaustive draws including nagashi, and mean win gain includes settlement extras. Shanten is measured before the candidate's draw for turns 1–6, 7–12 and 13 onward. Four games test execution only. Pure self-play averages are fixed by the rank distribution.

### Optional MLX comparison

The standalone MLX probe has no role in normal operation. With a native MLX prefix containing include/mlx and lib/libmlx.dylib, build using the following commands. A Homebrew ARM64 Tahoe bottle of MLX 0.32.4 was used locally.

```sh
prefix="$(brew --prefix mlx)"
cmake -S . -B build-mlx -DMJ_AI=OFF -DMLX_ROOT="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build build-mlx --target mlx_probe
DYLD_LIBRARY_PATH="$prefix/lib" build-mlx/mlx_probe
DYLD_LIBRARY_PATH="$prefix/lib" build-mlx/mlx_probe gpu
```

See [design decisions](DESIGN_DECISIONS.md) for implementation details, [verification status](PROGRESS.md) for measurements and limitations, and [the roadmap](IMPLEMENTATION_PLAN.md) for the test gates.
