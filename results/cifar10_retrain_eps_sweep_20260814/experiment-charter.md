# CIFAR-10 stronger-checkpoint and epsilon-sweep charter

- Question: Does a stronger but still small flattened F2F LIF checkpoint remove the current CIFAR-10 model-quality confound before an epsilon sensitivity study?
- Hypothesis: A preregistered 3072-512-10 F2F LIF training recipe reaches at least 50% clean CIFAR-10 test accuracy and improves by at least 8 percentage points over the retained 3072-256-10 checkpoint.
- Baseline: Full 10,000-image CIFAR-10 clean-test accuracy of `results/atva_camera_ready_20260814/e1_scale/cifar10/ftf_mlp_checkpoint.pt`.
- Primary metric and authoritative source: `metrics.accuracy_pct` in `baseline/result.json` and `test_metrics.accuracy_pct` in `treatment/result.json`.
- Minimum meaningful comparison: treatment test accuracy >=50% and treatment-minus-baseline >=8 percentage points.
- Repository and commit: local source base `5b62c325f720ea6164513b2185698d2e639a9275`; the remote checkout is a source snapshot without `.git`, so every executed script and checkpoint is SHA-256 bound.
- Effective configuration: CPU; F2F input/output; T=10; beta=0.9; threshold=1.0; one hidden layer of 512 neurons; 40 epochs; AdamW; learning rate 0.001; weight decay 0.0001; label smoothing 0.05; cosine schedule; random crop with padding 4 and horizontal flip; 45,000/5,000 deterministic train/validation split.
- Seeds and inputs: seed 0; torchvision CIFAR-10 files already present under `/home/hongchao/SNNV/data`; the test set is used once after validation-based model selection.
- Expected artifacts: immutable configs, baseline and treatment result JSON, epoch JSONL, checkpoint, stdout/stderr, attempt records, ledger, environment, hashes, and gate decision.
- Per-run timeout: 1,800 s baseline; 21,600 s training; later sweep attempts receive separate bounded configs.
- Campaign budget: 8 hours wall-clock on the MI CPU server, including training and any gate-approved sweep.
- Stop conditions: stop before the sweep if the training attempt crashes, times out, fails either accuracy gate, changes the architecture class, or cannot be replayed from retained artifacts.
- Allowed files/worktree: new files under `experiments/train_cifar10_f2f_stronger.py`, `tests/test_train_cifar10_f2f_stronger.py`, and `results/cifar10_retrain_eps_sweep_20260814/`; remote writes are restricted to their synchronized equivalents.
- Required approvals: the user explicitly authorized the MI-server training and follow-up task in this thread. GPU use is not authorized or available; CPU execution only.
- Non-goals: state-of-the-art CIFAR-10 accuracy, architecture search, robustness-aware checkpoint selection, convolutional/event-based support, or attributing any accuracy gain to an individual training-recipe component.
