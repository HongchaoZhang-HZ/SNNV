# SNNV Test & CI Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a green GitHub Actions CI gate for SNNV and make the core verifier installable/testable without the vision (`torchvision`) or SMT (`z3`) stack.

**Architecture:** Restructure `pyproject.toml` into core deps + optional extras; make the single `torchvision` import lazy so the `src/__init__` chain no longer requires it; guard the one z3-dependent test; quarantine 10 pre-existing functional failures with xfail/expectedFailure; add a 3-job (`lint`/`core`/`full`) uv-based workflow.

**Tech Stack:** Python ≥3.13, uv, pytest, pytest-cov, ruff, GitHub Actions (`astral-sh/setup-uv`).

## Global Constraints

- `requires-python = ">=3.13"`; CI Python matrix `["3.13", "3.14"]`.
- Toolchain is **uv**; never `pip install` directly in CI — use `uv sync --extra <name>`.
- Core deps (verbatim floors): `numpy>=2.2.1, scipy>=1.11.0, sympy>=1.12, highspy>=1.14.0, torch>=2.8.0, snntorch>=0.9.4, matplotlib>=3.10.6, pandas>=2.3.2, scikit-learn>=1.7.2, tqdm>=4.67.1`.
- Optional extras: `vision=["torchvision>=0.23.0"]`, `smt=["z3-solver>=4.15.3.0"]`, `test=["pytest>=8.4.2","pytest-cov>=5.0"]`, `all` enumerates all four packages.
- `snntorch` is **core** (light, broadly imported); only `torchvision` and `z3` are optional/gated.
- Quarantine mechanism: pytest-style tests → `@pytest.mark.xfail(reason=..., strict=False)`; `unittest.TestCase` methods → `@unittest.expectedFailure`.
- ruff initial ruleset only: `E9, F63, F7, F82` (syntax errors, broken asserts, undefined names — pyflakes' genuine-bug subset; style rules like F401/F403/F541/I deferred to a later cleanup pass to keep the gate green with zero churn). No coverage **gate** this phase (report only).
- Branch: work on `SpikingStar`. Commit after every task.

---

### Task 1: Restructure dependencies + tool config (`pyproject.toml`)

**Files:**
- Modify: `pyproject.toml`

**Interfaces:**
- Produces: extras `vision`, `smt`, `test`, `all`; `[tool.ruff]` config; `[tool.coverage]` config. Later tasks/CI call `uv sync --extra test` and `uv sync --extra all`.

- [ ] **Step 1: Rewrite `[project].dependencies` and add extras**

Replace the current `dependencies = [...]` block with core-only, and add extras:

```toml
dependencies = [
    "highspy>=1.14.0",
    "matplotlib>=3.10.6",
    "numpy>=2.2.1",
    "pandas>=2.3.2",
    "scikit-learn>=1.7.2",
    "scipy>=1.11.0",
    "snntorch>=0.9.4",
    "sympy>=1.12",
    "torch>=2.8.0",
    "tqdm>=4.67.1",
]

[project.optional-dependencies]
vision = ["torchvision>=0.23.0"]
smt = ["z3-solver>=4.15.3.0"]
test = ["pytest>=8.4.2", "pytest-cov>=5.0"]
all = [
    "torchvision>=0.23.0",
    "z3-solver>=4.15.3.0",
    "pytest>=8.4.2",
    "pytest-cov>=5.0",
]
```

- [ ] **Step 2: Add ruff + coverage config** (append to `pyproject.toml`)

```toml
[tool.ruff]
target-version = "py313"
line-length = 100

[tool.ruff.lint]
select = ["E9", "F63", "F7", "F82"]

[tool.coverage.run]
source = ["src"]
branch = true
```

- [ ] **Step 3: Verify core env resolves without torchvision/z3**

Run: `uv sync --extra test`
Expected: completes; `uv pip list | grep -E "torchvision|z3-solver"` prints nothing.

- [ ] **Step 4: Verify full env resolves**

Run: `uv sync --extra all && uv run python -c "import torchvision, z3; print('full OK')"`
Expected: `full OK`

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml
git commit -m "build: split deps into core + vision/smt/test/all extras; add ruff/coverage config"
```

---

### Task 2: Decouple the `torchvision` import (`snn_pack/utils.py`)

**Files:**
- Modify: `src/snn_pack/utils.py`
- Test: `tests/test_import_hygiene.py` (create)

**Interfaces:**
- Produces: `snn_pack.utils` importable with `torchvision` absent. `get_data_loaders` and `pgd_attack` behavior unchanged.

- [ ] **Step 1: Write the failing test**

Create `tests/test_import_hygiene.py`:

```python
"""Core package must import without the optional vision stack (torchvision)."""
import subprocess
import sys
import textwrap


def test_snn_pack_imports_without_torchvision():
    code = textwrap.dedent(
        """
        import sys
        class _Block:
            def find_spec(self, name, path=None, target=None):
                if name == "torchvision" or name.startswith("torchvision."):
                    raise ImportError("torchvision blocked for hygiene test")
                return None
        sys.meta_path.insert(0, _Block())
        sys.path.insert(0, "src")
        import snn_pack.utils  # noqa: F401  (must not import torchvision at module load)
        print("OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_import_hygiene.py -q`
Expected: FAIL — subprocess stderr contains `ModuleNotFoundError: No module named 'torchvision'` (raised by the blocked top-level import at `utils.py:10`).

- [ ] **Step 3: Make the torchvision import lazy + clean unused imports**

In `src/snn_pack/utils.py`, change the import header (lines 5-14). Remove the top-level
`from torchvision import datasets, transforms` and the unused `import matplotlib.pyplot as plt`:

```python
import random
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from snntorch import utils as snn_utils
import numpy as np
from .config import N_CLASSES, SEED
```

Inside `get_data_loaders`, add the lazy import as the first line of the body:

```python
def get_data_loaders(batch_size: int):
    """
    Returns train and test DataLoader objects for MNIST.
    ...
    """
    from torchvision import datasets, transforms  # lazy: optional 'vision' extra

    transform = transforms.Compose(
```

In `pgd_attack`, fix the latent undefined-name bug (`utils.reset` → `snn_utils.reset`,
matching the existing `from snntorch import utils as snn_utils` import):

```python
        snn_utils.reset(model)  # reset SNN state
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_import_hygiene.py -q`
Expected: PASS.

- [ ] **Step 5: Verify the 6 previously-blocked modules now collect**

Run: `python3 -m pytest tests/test_symbolic_lif_complete.py tests/test_ftf_star_rep.py tests/test_multilayer_propagation.py tests/test_ConvSNN.py tests/test_SNNContainer.py tests/test_ftf_boolean_spikes_alignment.py --collect-only -q`
Expected: collection succeeds (no `ModuleNotFoundError: torchvision`). (Some tests still FAIL when run — quarantined in Task 4.)

- [ ] **Step 6: Commit**

```bash
git add src/snn_pack/utils.py tests/test_import_hygiene.py
git commit -m "refactor(snn_pack): lazy torchvision import so core imports without vision stack"
```

---

### Task 3: Guard the z3-dependent test (`test_smt_baselines.py`)

**Files:**
- Modify: `tests/test_smt_baselines.py:1-5`

**Interfaces:**
- Produces: `test_smt_baselines` skips cleanly when `z3` is absent (core env) and runs when present (full env).

- [ ] **Step 1: Add the import guard at the top of the module**

Insert before the `from experiments.run_smt_baselines import ...` line:

```python
import pytest

pytest.importorskip("z3", reason="z3-solver is an optional 'smt' extra")
```

- [ ] **Step 2: Verify it skips (no collection error) without z3**

Run: `python3 -m pytest tests/test_smt_baselines.py -q`
Expected: `s` (skipped) / `no tests ran` — **not** an ERROR/`ModuleNotFoundError: z3`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_smt_baselines.py
git commit -m "test(smt): importorskip z3 so the suite collects without the smt extra"
```

---

### Task 4: Quarantine the 10 pre-existing failures

These are confirmed failing at `1abb681` (pre-LP-fix) — unrelated to recent work. Mark each so CI is green while the bug stays visible. **Do not change any assertion or production code.**

**Files:**
- Modify: `tests/test_end_to_end_integration.py` (1, unittest)
- Modify: `tests/test_propagate_symbolic_temporal.py` (1, unittest)
- Modify: `tests/test_symbolic_completeness.py` (2, unittest)
- Modify: `tests/test_symbolic_lif_complete.py` (1, unittest)
- Modify: `tests/test_ftf_star_rep.py` (4, pytest)
- Modify: `tests/test_multilayer_propagation.py` (1, pytest)

- [ ] **Step 1: Mark the 6 unittest-style methods with `@unittest.expectedFailure`**

Add the decorator (and `import unittest` already present) directly above each method:

`tests/test_end_to_end_integration.py` → above `def test_cnn_numeric_mode`:
```python
    @unittest.expectedFailure  # TODO(phase2): CNN flatten/shape bug — RuntimeError size mismatch 10x784 vs 3136
    def test_cnn_numeric_mode(self):
```
`tests/test_propagate_symbolic_temporal.py` → above `def test_star_to_temporal_zono_conversion`:
```python
    @unittest.expectedFailure  # TODO(phase2): star_t unexpectedly None after conversion
    def test_star_to_temporal_zono_conversion(self):
```
`tests/test_symbolic_completeness.py` → above `def test_symbolic_star_vertex_enumeration`:
```python
    @unittest.expectedFailure  # TODO(phase2): star.is_symbolic is False where symbolic expected
    def test_symbolic_star_vertex_enumeration(self):
```
`tests/test_symbolic_completeness.py` → above `def test_minkowski_sum_element_wise_with_identical_constraints`:
```python
    @unittest.expectedFailure  # TODO(phase2): minkowski element-wise identical-constraints mismatch
    def test_minkowski_sum_element_wise_with_identical_constraints(self):
```
`tests/test_symbolic_lif_complete.py` → above `def test_first_to_fire_constraint`:
```python
    @unittest.expectedFailure  # TODO(phase2): SOUNDNESS — neuron spikes >1 (first-to-fire violated)
    def test_first_to_fire_constraint(self):
```

- [ ] **Step 2: Mark the 4 pytest-style functions with `@pytest.mark.xfail`**

`import pytest` is already present in both files. Add above each function:

`tests/test_ftf_star_rep.py`:
```python
@pytest.mark.xfail(reason="TODO(phase2): reachability layer-count assert 2 == 4", strict=False)
def test_compute_reachability_small_epsilon():
```
```python
@pytest.mark.xfail(reason="TODO(phase2): get_layer_bounds ValueError", strict=False)
def test_get_layer_bounds():
```
```python
@pytest.mark.xfail(reason="TODO(phase2): get_layer_bounds_invalid_layer assertion", strict=False)
def test_get_layer_bounds_invalid_layer():
```
```python
@pytest.mark.xfail(reason="TODO(phase2): reachability verbose-mode assertion", strict=False)
def test_compute_reachability_verbose_mode():
```
`tests/test_multilayer_propagation.py` → above `def test_explicit_vs_symbolic_multilayer`:
```python
    @pytest.mark.xfail(reason="TODO(phase2): SOUNDNESS — symbolic lb not <= explicit min", strict=False)
    def test_explicit_vs_symbolic_multilayer(self):
```

- [ ] **Step 3: Verify the quarantined modules report 0 failures**

Run: `python3 -m pytest tests/test_end_to_end_integration.py tests/test_propagate_symbolic_temporal.py tests/test_symbolic_completeness.py tests/test_symbolic_lif_complete.py tests/test_ftf_star_rep.py tests/test_multilayer_propagation.py -q`
Expected: `0 failed` — failures now report as `xfailed`/`xpassed` (or expected-failures). No `failed`.

- [ ] **Step 4: Commit**

```bash
git add tests/test_end_to_end_integration.py tests/test_propagate_symbolic_temporal.py tests/test_symbolic_completeness.py tests/test_symbolic_lif_complete.py tests/test_ftf_star_rep.py tests/test_multilayer_propagation.py
git commit -m "test: quarantine 10 pre-existing failures (xfail/expectedFailure) with phase2 TODOs"
```

---

### Task 5: Add the CI workflow (`.github/workflows/ci.yml`)

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: extras from Task 1; guards/xfails from Tasks 2-4.
- Produces: `lint`, `core`, `full` jobs gating push/PR.

- [ ] **Step 1: Create the workflow**

```yaml
name: CI

on:
  push:
    branches: [main, SpikingStar]
  pull_request:
    branches: [main, SpikingStar]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --extra test
      - run: uv run ruff check .
      - run: uv run ruff format --check .
        continue-on-error: true  # advisory until a one-time format pass lands

  core:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.13", "3.14"]
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: uv sync --extra test
      - name: Core tests (no vision/smt stack)
        run: uv run pytest

  full:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.13", "3.14"]
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: uv sync --extra all
      - name: Full suite + coverage
        run: uv run pytest --cov=src --cov-report=term --cov-report=xml
      - uses: actions/upload-artifact@v4
        with:
          name: coverage-${{ matrix.python-version }}
          path: coverage.xml
```

- [ ] **Step 2: Validate the YAML parses**

Run: `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml')); print('yaml OK')"`
Expected: `yaml OK`

- [ ] **Step 3: Locally reproduce the `core` job result**

Run: `uv sync --extra test && uv run pytest`
Expected: `0 failed`, `0 errors`; the z3 test skipped; the 10 quarantined report xfail.

- [ ] **Step 4: Locally reproduce the `full` job result**

Run: `uv sync --extra all && uv run pytest`
Expected: `0 failed`, `0 errors`; `test_smt_baselines` runs; quarantined report xfail.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: add lint/core/full GitHub Actions workflow (uv, py3.13/3.14, coverage report)"
```

---

### Task 6: Document how to run the suite (`docs/testing.md`)

**Files:**
- Create: `docs/testing.md`

**Interfaces:**
- Produces: contributor-facing test instructions.

- [ ] **Step 1: Write the doc**

```markdown
# Running the tests

SNNV splits dependencies into a lightweight core and optional extras.

## Core (no vision/SMT stack)
    uv sync --extra test
    uv run pytest
Runs everything except the SMT baselines (skipped without the `smt` extra).

## Full suite
    uv sync --extra all
    uv run pytest --cov=src --cov-report=term

## Extras
- `vision` — `torchvision` (MNIST/dataset loaders)
- `smt` — `z3-solver` (SMT baseline comparisons)
- `test` — `pytest`, `pytest-cov`
- `all` — everything above

## Known quarantined tests
Ten tests are marked `xfail` / `expectedFailure` with `TODO(phase2)` notes —
pre-existing functional/soundness bugs tracked for the Phase 2 correctness layer.
Grep `TODO(phase2)` under `tests/` for the list.
```

- [ ] **Step 2: Commit**

```bash
git add docs/testing.md
git commit -m "docs: add test-running guide (core vs full extras, quarantined tests)"
```

---

## Self-Review

**Spec coverage:**
- Dependency restructure → Task 1. ✓
- Import decoupling (torchvision lazy) → Task 2. ✓
- Collection guard (z3) → Task 3. ✓
- Quarantine 10 failures → Task 4. ✓
- CI workflow (lint/core/full, matrix, uv) → Task 5. ✓
- Lint + coverage reporting → Tasks 1 (config) + 5 (jobs). ✓
- Test-running docs → Task 6. ✓
- Acceptance criteria 1-4 → exercised by Task 5 Steps 3-4 (local) and the CI jobs. ✓

**Placeholder scan:** No "TBD"/"handle appropriately"; every code/edit step shows exact content. The `TODO(phase2)` strings are intentional in-test tracking markers, not plan placeholders.

**Type/name consistency:** extra names (`vision`/`smt`/`test`/`all`) identical across Tasks 1, 5, 6; `snn_utils.reset` matches the existing `from snntorch import utils as snn_utils`; quarantine mechanism matches each file's style (unittest vs pytest) per Task 4.

**Marker audit (spec §3, optional):** intentionally omitted as a task — the spec marks it non-load-bearing (guards already make `core` green). Can be added later if a faster core lane is wanted.
