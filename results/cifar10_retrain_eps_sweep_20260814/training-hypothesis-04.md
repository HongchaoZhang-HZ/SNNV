# Training hypothesis 04: translation-compatible augmentation

- Prior result: the 3072-1024-10 crop/flip treatment reached 43.52% clean test accuracy and improved the 36.81% baseline by 6.71 percentage points, but failed both frozen gates. Its final augmented-train accuracy was 41.54% and best validation accuracy was 43.84%.
- Diagnosis: random crop moves the same visual feature among many independently weighted input coordinates. A flattened dense model has no convolutional weight sharing, so crop augmentation can consume capacity without learning the intended translation invariance.
- Hypothesis: replacing crop/flip with horizontal-flip-only augmentation will retain a bounded regularization effect while allowing the same 3072-1024-10 F2F LIF model to meet the unchanged >=50% clean-test and >=8 percentage-point improvement gates.
- Fixed semantics: T=10, beta=0.9, threshold=1.0, one hidden layer, seed 0, deterministic 45,000/5,000 train/validation split, AdamW, learning rate 0.001, weight decay 0.0001, label smoothing 0.05, cosine schedule, 80 epochs.
- Model selection: highest validation accuracy only; the CIFAR-10 test set is evaluated once after selection and robustness queries remain unavailable to training.
- Budget: 21,600 s external timeout; CPU only.
- Stop rule: if this treatment fails either clean-accuracy gate, retain it and stop the training search before epsilon verification. Do not lower the gate or select a checkpoint using test or robustness outcomes.
- Non-goal: convolutional support, a deeper F2F model, dropout, or an ablation attribution claim.
