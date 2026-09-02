# Training hypothesis 02: underfit correction

- Prior result: the preregistered 3072-512-10 crop/flip treatment completed at 42.51% clean test accuracy, improving the 36.81% baseline by 5.70 percentage points but failing both frozen gates.
- Diagnosis from the retained curve: best validation accuracy was 42.74% and final augmented-train accuracy was 40.89%; the model remained underfit rather than showing a train/validation divergence.
- Hypothesis: a 3072-1024-10 F2F LIF model trained without image augmentation or label smoothing for 80 epochs will meet the same >=50% clean-test and >=8 percentage-point improvement gates.
- Fixed semantics: T=10, beta=0.9, threshold=1.0, one hidden layer, seed 0, deterministic 45,000/5,000 train/validation split, AdamW, learning rate 0.001, weight decay 0, cosine schedule.
- Model selection: highest validation accuracy only; the CIFAR-10 test set is evaluated once after selection and robustness queries remain unavailable to training.
- Budget: 21,600 s external timeout; CPU only.
- Stop rule: if this treatment fails the clean-accuracy gate, retain it and stop before epsilon verification.
- Non-goal: attributing improvement to capacity, duration, or regularization separately.
