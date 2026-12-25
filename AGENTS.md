# Repository contract

Read both original specs in docs before changes. On macOS read the Word file with
`textutil -convert txt -stdout docs/mahjong_neural_codex_spec.docx`.
Preserve both originals. Record decisions, outstanding verification and actual test results in DESIGN_DECISIONS.md and PROGRESS.md as work proceeds.

* Local native C++23, CMake, Apple Silicon M2 8 GB. No Python runtime, online play, cloud services, external training data, imitation, other bots or auxiliary heads.
* Tenhou ranked four-player Hanchan with open tanyao and red fives. Exact pointer-free 320-byte state. Preserve observable information boundaries, simultaneous responses, ABI and schema tests.
* Random initialization. Only full-match, on-policy placement PPO. No updates before the cohort finishes. No archived games, persistent features or replay. Train only current seats. Keep seeds and checkpoint compatibility explicit.
* Prioritize rules and math before speed. Run relevant native tests for each change. Never claim strength or device support by inference. Keep commands reproducible and tracked files free of generated artifacts and secrets.
* Only short verification runs. Obtain user approval before long training, committing, or pushing. Never force-push.

## Phase 2
Keep GUI dependencies optional and out of the training executable. Observer sessions must never train, alter checkpoints or retain matches. Use only public data and the selected player's own information in ordinary views. Label privileged predictions explicitly. Preserve machine-readable aggregate results, exclude generated weights and game-level data. The Phase 2 user authorized one timed experiment including stability, up to 60 minutes total. Check PROGRESS.md for consumption before any continuation. This is not ongoing authorization for later runs.
