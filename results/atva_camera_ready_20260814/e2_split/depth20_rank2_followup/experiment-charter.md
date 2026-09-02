# E2 Rank-2 Depth-20 Follow-up Charter

- Question: For the only pre-registered E2 pair with a structural depth-trajectory difference, does extending max depth from 6 to 20 change paired outcome, certified depth, solved-subproblem cost, or min-gap trajectory across selected, influence, and choice-influence?
- Trigger: The completed ten-rank E2 ablation found identical outcomes on every rank, but rank 2/sample 2 had 280 solved subproblems for influence versus 418 for selected and choice-influence through depth 6.
- Scope classification: This is a gated follow-up of the existing RQ2 split-strategy hypothesis, not a new research question.
- Completed baseline evidence: e2-selected-rank2-attempt1 at max depth 6, status success, exit 0.
- Follow-up control arm: selected at max depth 20, executed and audited before the two comparison arms.
- Primary metric: paired outcome and certified depth within max depth 20 and the 660-second external cap, sourced from each result.json.
- Secondary metrics: solved subproblems and per-depth min-gap trajectory. Timing is descriptive only because the comparison arms may run concurrently.
- Minimum meaningful comparison: any paired outcome/certified-depth difference, or persistence/reversal of the observed solved-subproblem trajectory.
- Fixed configuration: MNIST, sample rank 2/sample 2, epsilon 0.10, k 20, top pixels, T 10, hidden 64, beta 0.9, threshold 1.0, workers 2, seed 0, highspy, one thread, CPU.
- Per-attempt budget: GNU timeout --kill-after=30s 660s.
- Campaign budget: exactly three unique attempt1 arms, selected first, then at most two comparisons concurrently; never more than three concurrent.
- Stop conditions: code/checkpoint hash mismatch; original or follow-up sample/pixel/backend/thread/worker mismatch; malformed control artifact. Timeout/failure artifacts are retained.
- Allowed writes: this depth20_rank2_followup directory only.
- Non-goals: no other rank, dataset, parameter, rerun, publication, paper edit, or report edit.
