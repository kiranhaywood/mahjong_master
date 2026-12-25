# Implementation and verification sequence

1. Reconcile the original engine v1.1 and neural v1.0 contracts. Inspect the native toolchain, compile a tensor probe and check actual device execution.
2. Establish the exact state ABI, tile and history codecs, external deal RNG and meld helpers. Verify every identity, history operand, metadata limit, wall and offset.
3. Build independent hand evaluation, then a shared lookup implementation. Differential-test complete hands, waits, shanten and efficiency.
4. Implement yaku, payment and game transitions together with the policy map. Exercise rare deterministic rule cases, conservation and complete seeded games.
5. Define the filtered view, mathematical features, candidate simulation and separate privileged tensors. Check hidden perturbations, dimensions and permutations.
6. Implement the small configurable network, gathered actions, stable joint masking and placement critic. Check gradients, actor symmetry, CPU/device agreement and checkpoint round trips.
7. Add synchronized simulation, memory limits, per-seat trajectories, PPO and resumable cycles. Test GAE, clipping, old-policy consistency, genuine parameter changes, historical filtering and continuation.
8. Run balanced evaluation and component and cycle profiles. Record actual elapsed times, memory, constraints and remaining verification. Keep prolonged training opt-in.

## Gate status

The original eight implementation stages now have executable checks. Use the state, eval, score, game, observation and protocol CTest targets for stages 2–5. The backend, network and training targets cover stages 1, 6 and 7. Stage 8 commands, results and open validation work are in PROGRESS.md. Independent rare-rule equivalence, scaled strength evaluation and sustained hardware characterization remain open.

## Phase 2 assignment

1. Reconcile the unchanged specifications with the source and the ranked Tenhou manual. Independently enumerate complete sets, special hands, physical visibility and post-discard additions. Stress full matches and simultaneous settlement. Cross-check FP64 reference losses, normalization, Adam, actor isolation, deterministic resume and devices.
2. Establish Release, Debug and sanitizer gates. Collect a baseline profile and vary cohort size from 8 through 256 with pressure checks. Compare selected worker, thread, batching, padding, critic, device and epoch alternatives. Optimize only after measurement and recheck numerical behavior.
3. Choose a measured small configuration. Use a new seed and directory, a short stability gate and a timed pure self-play run targeting 30–31 minutes total. Terminate on invalid loss, invalid reconstruction or unsafe memory. Keep the initial reference and intermediate checkpoints. Count stability within the one-hour total.
4. Compare initial, early, middle and final weights on common held-out deals with balanced seats. Save only aggregate metrics, paired uncertainty and learning curves. Diagnose a null result without extending training.
5. Build optional Qt 6 Widgets observer with a read-only model, per-seat inference, native table, inspector and results. Verify against headless play, including hidden-tile filtering, seeded replay, forced responses, input errors and unchanged weights. Keep CLI independent of Qt.
6. Report measured outcomes, ambiguities, reproducible commands and limitations. No Git commit or push.
