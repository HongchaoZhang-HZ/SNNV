# SNNV Test & CI Foundation — Design (Phase 1)

- **Date:** 2026-06-26
- **Status:** Approved (design)
- **Reference model:** NNV (verivital/nnv) — emulate its *testing philosophy*
  (one test module per set type, reachability-correctness tests, example/
  benchmark instances as tests), adapted to Python / pytest / GitHub Actions.
- **This is Phase 1 of 2.** Phase 2 (NNV-style correctness layer) is a separate
  spec; see [Phase 2 preview](#phase-2-preview-out-of-scope).

## Context

SNNV is a Python star-set verification toolbox whose architecture mirrors NNV
(`Star`, `Zono`, `ImageStar`, `ImageZono`, `TemporalStar`). Current testing state:

- **No CI.** `.github/` was removed in an earlier commit; no workflows exist.
- pytest **is** configured in `pyproject.toml` (`testpaths`, `--strict-markers`,
  markers `unit`/`integration`/`slow`, run scripts). 25 test modules in `tests/`.
- All heavy dependencies (`torch`, `torchvision`, `snntorch`, `highspy`,
  `z3-solver`) are listed as **required** in `[project].dependencies`.
- On a *partial* local env (no `torchvision`/`z3`), **7/25 modules fail at
  collection** and **4 tests fail**. In a full `uv sync` these would install,
  so the collection errors are an env-coupling/hygiene issue, not missing CI deps.
- The only structural coupling of **core** code to heavy deps is
  `src/snn_pack/utils.py:10-11` (top-level `from torchvision ...` /
  `from snntorch ...`), which poisons `src/__init__.py` →
  `from .snn_pack import *`. The core set geometry (`star.py`, `zono.py`,
  `temporal_star.py`, `lp_solve.py`) imports **no** heavy deps. `z3` is used
  **only** under `experiments/`, never in `src/`.

## Goals

1. A GitHub Actions gate that runs on push/PR and is green.
2. The core verifier (set geometry + LP) is testable **without** the SNN / vision
   / SMT stack — a genuine lightweight install.
3. Zero collection errors; the 4 known failures quarantined (not hidden).
4. Lint + coverage **reporting** wired in.

## Non-goals (deferred to Phase 2)

- New NNV-style correctness tests (reachability soundness, per-set-type audit,
  reachability-vs-brute-force, benchmark instances as tests).
- Coverage **gate** (threshold enforcement).
- Fixing the 4 pre-existing functional bugs.
- Nightly/scheduled benchmark smoke runs.

## Locked decisions

| Decision | Choice |
|---|---|
| Reference | NNV philosophy, adapted to pytest + GitHub Actions |
| Phasing | Phase 1 = CI foundation (this spec); Phase 2 = correctness layer |
| Dep structure | Optional extras + decouple core from heavy imports |
| CI shape | `lint` + `core` (lightweight) + `full` (everything) jobs |
| 4 failures | Quarantine via `xfail(strict=False)` + tracked TODO |
| Coverage | Report only, no gate |

## Design

> **Refinement (found during planning):** `snntorch` (0.9.4) is light, already
> installed, and imported broadly (`config.py`, `ConvSNN.py`, `SNNContainter`),
> so it stays **core**. Empirically, the *only* deps that block collection are
> **`torchvision`** (single import at `utils.py:10`, reached via the
> `src/__init__ → snn_pack → utils` chain) and **`z3`** (`experiments/` only,
> used by one test). `import snntorch` works today; making `torchvision` lazy
> unblocks all 6 torchvision-gated modules.

### 1. Dependency restructure (`pyproject.toml`)

- **Core `dependencies`:** `numpy, scipy, sympy, highspy, torch, snntorch,
  matplotlib, pandas, scikit-learn, tqdm`.
- **`[project.optional-dependencies]`:**
  - `vision = ["torchvision>=0.23.0"]`
  - `smt = ["z3-solver>=4.15.3.0"]`
  - `test = ["pytest>=8.4.2", "pytest-cov>=5.0"]`
  - `all = ["torchvision>=0.23.0", "z3-solver>=4.15.3.0", "pytest>=8.4.2",
    "pytest-cov>=5.0"]` (enumerated explicitly; no self-reference).

### 2. Import decoupling

- Make `src/snn_pack/utils.py`'s `torchvision` import **lazy** — move
  `from torchvision import datasets, transforms` into `get_data_loaders`
  (its only user). Remove the unused `import matplotlib.pyplot as plt`.
  `snntorch` stays core (its `pgd_attack` use can stay top-level; fix the
  latent `utils.reset` → `snn_utils.reset` name reference while there).
- Acceptance: `python -c "import sys; sys.path.insert(0,'src');
  import snn_decomp.sets.star"` works in an env **without** `torchvision`.

### 3. Test-suite hardening

- **Collection guard.** Only `test_smt_baselines.py` needs one: add
  `pytest.importorskip("z3")` at the top so it skips cleanly without z3. (No
  test uses `torchvision` at runtime, so the lazy-import fix in §2 unblocks the
  other 6 modules with no per-test guard.)
- **Quarantine the 10 pre-existing failures** (the original 4 that collected,
  plus 6 hidden behind the torchvision collection error — all confirmed failing
  at commit `1abb681`, before the LP fix, so unrelated to it) with
  `@pytest.mark.xfail(reason="<tracked: …>", strict=False)` and a `# TODO`:
  1. `test_end_to_end_integration.py::TestEndToEndCNN::test_cnn_numeric_mode`
     — `RuntimeError: size mismatch (10x784 vs 3136)` (CNN flatten/shape bug).
  2. `test_propagate_symbolic_temporal.py::...::test_star_to_temporal_zono_conversion`
     — `star_t` unexpectedly `None`.
  3. `test_symbolic_completeness.py::...::test_symbolic_star_vertex_enumeration`
     — `star.is_symbolic` is `False`.
  4. `test_symbolic_completeness.py::...::test_minkowski_sum_element_wise_with_identical_constraints`.
  5. `test_ftf_star_rep.py::test_compute_reachability_small_epsilon` — `assert 2 == 4`.
  6. `test_ftf_star_rep.py::test_get_layer_bounds` — `ValueError`.
  7. `test_ftf_star_rep.py::test_get_layer_bounds_invalid_layer` — `AssertionError`.
  8. `test_ftf_star_rep.py::test_compute_reachability_verbose_mode` — `AssertionError`.
  9. `test_multilayer_propagation.py::...::test_explicit_vs_symbolic_multilayer`
     — symbolic lower bound not ≤ explicit min (soundness).
  10. `test_symbolic_lif_complete.py::...::test_first_to_fire_constraint`
      — neuron spikes >1 (first-to-fire violation).
  `strict=False` so an accidental fix doesn't turn CI red; each gets a tracking
  TODO. Several (9, 10) are soundness bugs flagged for Phase 2.
- **Marker audit.** Tag the SMT module `integration`; tag genuinely heavy
  reachability tests `slow`. Optional refinement so the `core` job can select
  `-m "not integration"`; not load-bearing since guards already make core green.

### 4. CI workflow (`.github/workflows/ci.yml`)

- **Triggers:** `push` and `pull_request` to `main` and `SpikingStar`.
- **Toolchain:** `astral-sh/setup-uv`; Python matrix **[3.13, 3.14]**
  (`requires-python >= 3.13`).
- **Jobs:**
  - `lint` — `ruff check` + `ruff format --check`.
  - `core` — `uv sync --extra test` → `pytest -m "not integration"`
    (geometry / LP / symbolic). Fast feedback; no vision/SMT install.
  - `full` — `uv sync --extra all` → `pytest` (entire suite incl. SNN/CNN/SMT);
    coverage collected here.
- `core` and `full` run across the Python matrix; `lint` runs once.

### 5. Lint + coverage

- **ruff** (`[tool.ruff]` in `pyproject.toml` or `ruff.toml`): minimal initial
  rule set — pyflakes `F`, runtime errors `E9`, unused imports, import sort `I`.
  Kept minimal to avoid day-1 churn across 25 modules. `ruff format --check`
  may be **non-blocking** initially if a large diff surfaces; a one-time
  `ruff format` pass can be proposed separately.
- **coverage** via `pytest-cov` on the `full` job:
  `--cov=src --cov-report=term --cov-report=xml`, uploaded as a CI artifact.
  **Report only — no threshold gate** (gate lands in Phase 2).

## Deliverables

- `pyproject.toml` — extras + ruff/coverage config.
- `src/snn_pack/utils.py` — lazy `torchvision` import, drop unused matplotlib.
- `pytest.importorskip("z3")` in `test_smt_baselines.py`.
- `xfail` markers on the 10 quarantined tests (across 5 modules).
- `.github/workflows/ci.yml`.
- `ruff.toml` (or `[tool.ruff]`).
- Short "running the tests" notes (README section or `docs/testing.md`).
- This design spec.

## Acceptance criteria (validation — "test the testing")

1. In an env **without** `torchvision`/`z3`:
   `uv sync --extra test && pytest` → **0 collection errors, 0 failures**
   (z3 test skips; the 10 quarantined report `xfail`).
2. `import snn_decomp.sets.star` succeeds **without `torchvision`** installed.
3. With `--extra all`: the full suite runs; the 10 quarantined tests report
   `xfail` (not `fail`); `test_smt_baselines` runs (z3 present); no collection
   errors.
4. CI: `lint`, `core`, `full` jobs all green on the matrix.

## Phase 2 preview (out of scope)

- **Reachability soundness:** LP box bounds enclose sampled forward-pass outputs
  for `Star`/`Zono`/`TemporalStar` (the NNV correctness pattern).
- **Per-set-type coverage audit:** one focused module per set type; fill gaps.
- **Reachability vs brute force** on small networks.
- **Benchmark instances as tests** (small fixtures, like `thin_lp.npz`).
- **Coverage gate** (threshold) and **nightly benchmark smoke**.
- Fix the 4 quarantined failures.
