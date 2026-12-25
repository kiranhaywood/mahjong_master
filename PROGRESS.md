# Verification and handoff

The local ARM64 application runs complete four-player Hanchan, encodes observations, trains from random weights, saves and resumes PPO, evaluates against frozen copies and profiles the full cycle. The original specs are unchanged. Read [decisions](DESIGN_DECISIONS.md) before changing the engine or network and [README](README.md) for commands.

## Latest checks on the M2 MacBook Air

Apple Clang 21.0.0, C++23, CMake 3.31.8, LibTorch 2.8.0, macOS 26.5.2. Mach-O arm64 binary verified with file. No runtime Python, CUDA, human games or pretrained models. The development sandbox hides Metal. Device checks ran on the same Mac outside the sandbox.

| Gate | Observed result |
|---|---|
| Release | CTest 9/9, 12.43 s |
| AddressSanitizer and UndefinedBehaviorSanitizer | CTest 9/9, 28.54 s, project built at -O1 |
| ABI | GameState 320 bytes, alignment 8. Wall, hands, history and flags offsets 48, 132, 184, 319. Record 368 bytes |
| Structural evaluation | 20,312,500 shared table bytes. 3,000 seeded hands compared with rank DP. Improving draws enumerated directly, independent standard DP on the first 120 hands |
| Rules and settlement | 30 seeded matches, 54,804 steps with tile ownership, red counts, waits and score checks. Synthetic tests for five aborts, multiple winners, no-yaku furiten, late riichi, kans, pao, nagashi, progression, yaku families and fu |
| Inputs | All 157 action IDs generated and encoded. 7,170 perturbations across all five phases left actor bytes unchanged. Covered claimed tiles, public safety timing, duplicate indicators, no hidden ura, slot reordering, padding and red variants |
| Model | 200,487 observable or 227,111 privileged parameters. Checked suit swap, hidden isolation, gathered vs dense, extreme logits, clipped gradients and a synthetic policy update. CPU convolution paths differed by at most 2.98e-8 on the output fixture |
| Optimizer and restart | Matched old log probabilities and values, linked GAE, partial minibatches, weight changes and frozen weights. Restarting from a CPU checkpoint with one worker instead of two reproduced final states, actions, advantages and weights exactly |
| Native Metal | Full CPU/MPS output differences at most 2.39e-7 on the comparison batch. Gradient L2 differences at most 5.52e-7 over four updates with batch sizes 12 and 128. Adam and reload passed. No CPU fallback for missing GPU ops |
| MLX | Native 0.32.4 dilated convolution forward and backward, batch 16, one warm-up, 50 iterations. CPU 1.396 ms, Metal 1.140 ms. Only this numerical probe is implemented in MLX |

## Short profiles

Release, small model, FP32, seed 42, one LibTorch CPU thread, privileged critic, one PPO epoch. First three rows use two simulator workers, max inference batch 32 and minibatch 128. The last uses four workers and both limits at 256. Cycle includes validated checkpoints. RSS is peak per process, not total system or GPU memory.

| Run | Trainable / frozen decisions | Updates | Play s | PPO s | Cycle s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU, four games, pure | 4,261 / 0 | 34 | 1.57 | 1.74 | 3.35 | 453.7 |
| CPU, resumed, four games, 3+1 | 3,204 / 1,076 | 26 | 1.84 | 1.25 | 3.14 | 419.5 |
| Metal, four games, pure | 4,261 / 0 | 34 | 16.03 | 5.34 | 21.62 | 957.1 |
| CPU, eight games, pure | 8,388 / 0 | 33 | 2.10 | 3.62 | 5.76 | 732.6 |

The pure CPU run recorded 1,568,048 bytes, L2 parameter change 1.20083, KL about 0.00002 and 2,450 optimized samples/s. The four-game mean inference batch was only 3.06. The same workload on Metal recorded L2 change 1.20103. Initial unbucketed Metal timing was 75.32 s with larger average gradient norms. After padding lengths to buckets of 24, the complete run's CPU and Metal preclip means were 0.27288 and 0.27293. Independent 2+2 testing also excluded all historical decisions. These small checks do not establish long-run equivalence.

For a repeatable profile from the root, use the README environment and a fresh run path.

```sh
build/mahjong profile --config configs/smoke.cfg --privileged 1 --run runs/check
build/mahjong train --resume runs/check/latest.pt --history 1 --opponent runs/check/initial.pt
build/mahjong evaluate --resume runs/check/latest.pt --games 4
build/mahjong profile --config configs/small.cfg --privileged 1 --games 8 --epochs 1 --run runs/check-eight
```

The ignored local run `runs/final-check` contains the two-cycle CPU checkpoint and its frozen initial policy. Balanced one-seat greedy evaluation against that initial policy used four independent games and seed 910420. Mean reward was −0.50, approximate 95% interval [−2.20, 1.20], average placement 3.0. A separate sampling check returned +0.25 and 2.25. Neither test demonstrates improvement. No prolonged training was run.

## Performance investigations

* The tile-count test initially treated the white dragon as a five. Fixed the distinction in tests and history. Corrected scoring fixtures that confused a pinfu wait with a closed wait and seat 3 with a nondealer in South 4.
* The original native MPS probe passed but the full model exposed strided gather errors and absent native GroupNorm backward. See DESIGN_DECISIONS.md for the fixes. The CPU four-game PPO phase measured 5.48 s with native Conv1d, 2.98 s with temporal matrix multiplication and 1.64 s using it on both branches in the training test. The faster path uses more working memory.
* Final CPU benchmark with 32 random legal matches and batch 64 recorded 1,787 Hanchan/s, 3.26 million decision windows/s and 1.90 million meaningful choices/s without neural inference. Table warm-up 0.139 s. Repeated-hand shanten 15.95 million/s, independent DP 86,477/s, efficiency 3.79 million/s, legal generation 3.64 million/s. Reused phase fixtures measured 114–177 thousand encodings/s and 6,450–22,499 gathered inferences/s. Counts vary with history length. Maximum 120-event, 14-candidate privileged small forward estimate 3.38 million multiply-accumulates excluding reductions, elementwise ops and activation functions. Medium observable forward benchmark also ran.

## Limits and next checks

* The implementation follows the selected rules and synthetic fixtures. Independent Tenhou equivalence remains unverified. Priorities for independent synthetic or authoritative examples are triple ron on a pending declaration, overlapping abort conditions, simultaneous nagashi, formal fifth-copy edge cases, hidden no-yaku pass timing, liability after a concealed kan and the FAQ's unspecified ceiling. The chosen treatments are documented. No human play records were used.
* The project is ready for short local experiments. Playing strength, sustained thermals, energy, swap behavior, a 256-match training cohort, long retention schedules, and large-preset training have not been established. No approval for prolonged training was assumed. The memory guard estimates peak workspace. Verify memory pressure when scaling.
* CPU auto selection reflects the measured small cohorts. End-to-end MLX, hardware counters, reduced precision, alternative normalizers and layout experiments are outside the verified baseline. Fixed evaluation uses three copies of one reference checkpoint and independent seeds. There is no paired bootstrap report or claim of external rank.
* No build blocker remains. For further work, start with the rare-rule verification above, then measure worker/batch choices and larger fixed panels before drawing strength conclusions. Do not commit, push or launch prolonged training without user approval.

## Phase 2 in progress
Read both unchanged contracts, instructions, design, status, setup, source and tests. Plan appended to IMPLEMENTATION_PLAN.md. The new assignment authorizes one bounded learning experiment after audit and profiles. No budget consumed at audit start.
