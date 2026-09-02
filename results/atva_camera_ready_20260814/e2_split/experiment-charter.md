# E2 Split-Strategy Experiment Charter

- Question: Does the paper's static selected ordering change paired certificate outcomes by depth 6, or the cost of the same conclusion, versus influence and choice-influence on medium-regime MNIST k=20 queries?
- Hypothesis: Split strategy materially changes at least one paired certificate outcome or certified-depth trajectory among sample ranks 0-4.
- Baseline: selected strategy, completed for all ranks 0-4 before comparison launch.
- Primary metric and authoritative source: per-rank robust/certificate outcome by depth 6 from each attempt result.json.
- Minimum meaningful comparison: any paired outcome difference, or a certified-depth trajectory difference; wall time is compared only for like outcomes.
- Repository and commit: /home/hongchao/SNNV; campaign-declared commit 5b62c325; executable script fingerprint recorded in fingerprints.json.
- Effective configuration: MNIST, epsilon 0.10, k 20, top pixels, T 10, hidden 64, beta 0.9, threshold 1.0, max depth 6, workers 2, seed 0, highspy, one thread for OMP/MKL/OPENBLAS/HiGHS, CUDA disabled.
- Seeds and inputs: model seed 0; sample ranks 0-4 paired identically across arms.
- Expected artifacts: immutable config, command, combined stdout/stderr log, result JSON when produced, timing/status metadata, hashes, append-only ledger.
- Per-run timeout: GNU timeout --kill-after=30s 660s.
- Campaign budget: at most 15 processes, at most five concurrent, ranks 0-4 only; stop after selected structural failure; stop after five ranks if all three arms have identical outcomes and depth trajectories.
- Stop conditions: selected nonzero exit, missing/malformed selected result, unrecognized result structure, or frozen campaign stop rule.
- Allowed files/worktree: /home/hongchao/SNNV/results/atva_camera_ready_20260814/e2_split and E2-prefixed files under the sibling logs directory only.
- Required approvals: no GPU, paid, distributed, or broadened compute authorized; this bounded CPU run is explicitly requested.
- Non-goals: no new ranks/settings, no paper or final-report edits, no publication/merge/scheduling.
