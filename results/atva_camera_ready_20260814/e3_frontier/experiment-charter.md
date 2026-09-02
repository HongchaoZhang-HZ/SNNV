# E3 foreground-fraction experiment charter

- Question: Does the frozen paired 15D+5L setting remain certifiable for the existing ten-image frontier set?
- Hypothesis: Increasing foreground pixels from 17D+3L to 15D+5L reduces the adaptive certified fraction at epsilon 0.10 and k=20.
- Baseline: Reproduce image 0 from the retained 17D+3L, epsilon 0.10, pixel_seed 0 artifact before treatment.
- Primary metric and authoritative source: Certified fraction from hashed per-attempt result JSON records plus external exit status.
- Minimum meaningful comparison: Paired outcomes for image indices 0,1,2,3,4,5,6,7,10,11 without reselection.
- Repository and commit: Local campaign commit 5b62c325f720ea6164513b2185698d2e639a9275; remote snapshot has no .git metadata.
- Effective configuration: e3_config.json, frozen before baseline.
- Seeds and inputs: MNIST image indices 0,1,2,3,4,5,6,7,10,11; pixel seed 0.
- Expected artifacts: Unique output JSON/CSV/TeX when emitted, stdout, stderr, status JSON, hashes, and append-only ledger.
- Per-run timeout: GNU timeout 660 seconds with 30-second kill grace; internal adaptive timeout 600 seconds for treatment.
- Campaign budget: At most 7260 process-seconds and 1980 wall seconds; at most five treatment processes concurrently.
- Stop conditions: Structural baseline mismatch, fingerprint drift, budget exhaustion, or requested scope expansion.
- Allowed files/worktree: Only results/atva_camera_ready_20260814/e3_frontier and campaign logs prefixed e3_.
- Required approvals: User explicitly authorized the bounded CPU commands in the E3 assignment; no GPU, paid, distributed, or additional long-running compute.
- Non-goals: No new settings, reruns, paper edits, publication, merging, scheduling, or new research question.
