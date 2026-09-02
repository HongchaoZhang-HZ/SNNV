# Training hypothesis 03: capacity with regularization

- Prior results: the 3072-512-10 crop/flip treatment reached 42.51% clean test accuracy and remained underfit; the 3072-1024-10 unaugmented treatment reached 37.72% clean test accuracy and overfit (93.94% final train versus 34.44% final validation accuracy).
- Hypothesis: combining the 1024-neuron hidden layer with crop/flip augmentation, label smoothing 0.05, and weight decay 0.0001 will meet the unchanged >=50% clean-test and >=8 percentage-point improvement gates.
- Fixed semantics: T=10, beta=0.9, threshold=1.0, one hidden layer, seed 0, deterministic 45,000/5,000 train/validation split, AdamW, learning rate 0.001, cosine schedule, 80 epochs.
- Model selection: highest validation accuracy only; the CIFAR-10 test set is evaluated once after selection and robustness queries remain unavailable to training.
- Budget: 21,600 s external timeout; CPU only.
- Stop rule: if this treatment fails the clean-accuracy gate, retain it and stop before epsilon verification. A deeper flattened F2F model may then be considered as a separate hypothesis because the symbolic verifier supports multiple dense LIF layers, but it requires a separately validated training and loading path.
- Non-goal: attributing improvement to capacity, duration, augmentation, or regularization separately.
