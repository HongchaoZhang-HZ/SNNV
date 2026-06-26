# SNNV Illustration Site Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Sphinx site under `site/` that explains SNNV (core idea + how the spiking-star representation works) with two interactive vanilla-JS panels: a live concept playground and a results browser over the real benchmark data.

**Architecture:** Mirror the sibling `AIxOPT/site/` — Sphinx + furo + sphinx_design + MyST, `_static/custom.css` for hero/cards, and JS panels (`_static/<panel>/{app.js,style.css}`) embedded into `.rst` pages via a `<div id>` placeholder + `<script>`. The playground computes a real sound+complete star-set verdict for a fixed 2-input toy network in-browser; the results browser renders a JSON projection of `experiments/outputs/*.json` produced by a Python build script.

**Tech Stack:** Sphinx 7+, furo, sphinx_design, myst_parser (Python doc build); vanilla ES-module JavaScript + Canvas/SVG (no npm, no chart libs); Node 18+ to run the one JS unit test; Python 3.10+ for the data build script.

## Global Constraints

- Site root is `site/` at the SNNV repo root (sibling layout to `AIxOPT/site/`).
- Accent color: indigo `#5e35b1` (light) / `#b39ddb` (dark). Reuse AIxOPT CSS class names: `.hero-banner`, `.feature-grid`, `.feature-card`, `.hero-badge`, `.metric-table`, `.dr-heading`.
- No npm/bundler. JS panels are plain ES modules loaded with `<script type="module">`.
- **Accuracy (hard):** every user-facing number is either the playground's own in-browser computation or a verbatim field from a source JSON. The build script copies only fields present and skips missing ones — never invents numbers.
- Source result file: `experiments/outputs/table1_uniform_k5_eps005_full_depth.json` (top-level `epsilon=0.05, k=5, seed=0`; 4 datasets × 20 rows). SMT summaries under `experiments/outputs/baselines/**/smt_baseline_summary.json`.
- Prose register (user style): concise, scientific, result-focused. No marketing filler.
- Each `.rst` page that is created adds its own entry to the `index.rst` `toctree` so every intermediate `sphinx-build` is warning-clean.
- Playground is labeled an illustrative toy network, explicitly distinct from the paper's models.

---

### Task 1: Sphinx scaffold that builds clean

**Files:**
- Create: `site/conf.py`
- Create: `site/requirements.txt`
- Create: `site/index.rst`
- Create: `site/_static/.gitkeep`
- Create: `site/.gitignore`

**Interfaces:**
- Produces: a buildable Sphinx project rooted at `site/`; `html_static_path = ["_static"]`; furo theme; `index` is the master doc with an (initially single-entry) `toctree`.

- [ ] **Step 1: Create `site/requirements.txt`**

```text
sphinx>=7.0
furo
sphinx-design
myst-parser
```

- [ ] **Step 2: Create `site/conf.py`**

```python
project   = "SNNV"
copyright = "2026, SNNV authors"
author    = "SNNV authors"
release   = "0.1"

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "myst_parser",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "substitution",
    "tasklist",
    "smartquotes",
]
suppress_warnings = ["myst.header"]

templates_path   = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme       = "furo"
html_title       = "SNNV"
html_static_path = ["_static"]
html_css_files   = ["custom.css"]

html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary":        "#5e35b1",
        "color-brand-content":        "#5e35b1",
        "color-admonition-background": "#ede7f6",
    },
    "dark_css_variables": {
        "color-brand-primary": "#b39ddb",
        "color-brand-content": "#b39ddb",
    },
}
```

- [ ] **Step 3: Create `site/.gitignore`**

```text
_build/
```

- [ ] **Step 4: Create `site/_static/.gitkeep`** (empty file, so the dir exists).

- [ ] **Step 5: Create `site/index.rst`** (minimal, master doc — no toctree yet; the toctree is introduced in Task 2, so the Task 1 `-W` build has no empty-toctree edge case)

```rst
SNNV
====

Robustness verification for first-to-fire (F2F) LIF spiking neural networks.
```

- [ ] **Step 6: Install deps and build**

Run:
```bash
cd site && python -m pip install -r requirements.txt && python -m sphinx -b html . _build/html -W
```
Expected: ends with `build succeeded` and no warnings (the `-W` flag turns warnings into errors). `site/_build/html/index.html` exists.

- [ ] **Step 7: Commit**

```bash
git add site/conf.py site/requirements.txt site/index.rst site/_static/.gitkeep site/.gitignore
git commit -m "feat(site): scaffold Sphinx project for SNNV illustration site"
```

---

### Task 2: Brand CSS + landing page (hero + feature cards)

**Files:**
- Create: `site/_static/custom.css`
- Modify: `site/index.rst` (replace body with hero + feature grid; keep toctree)

**Interfaces:**
- Consumes: Task 1 scaffold.
- Produces: `.hero-banner`, `.feature-grid`, `.feature-card`, `.hero-badge`, `.dr-heading`, `.metric-table` styles available site-wide; landing page with cards linking to `core_idea`, `spike_star`, `playground`, `results`, `setup` (pages created in later tasks; their toctree entries are added by those tasks).

- [ ] **Step 1: Create `site/_static/custom.css`** (adapted from `AIxOPT/site/_static/custom.css`, indigo accent)

```css
/* ---- hero ---- */
.hero-banner {
  background: linear-gradient(135deg, #5e35b1 0%, #7e57c2 100%);
  color: #fff;
  border-radius: 14px;
  padding: 2.2rem 2rem;
  margin: 0 0 1.6rem;
}
.hero-banner h1 { color: #fff; margin: 0 0 .5rem; font-size: 2.1rem; }
.hero-banner p  { margin: 0 0 1rem; max-width: 60ch; line-height: 1.5; opacity: .96; }
.hero-badges { display: flex; flex-wrap: wrap; gap: .5rem; }
.hero-badge {
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
  border-radius: 999px; padding: .2rem .7rem; font-size: .8rem; font-weight: 600;
}
/* ---- feature grid ---- */
.feature-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 1rem; margin: 1rem 0 2rem;
}
.feature-card {
  display: block; border: 1px solid var(--color-background-border, #e0e0e0);
  border-radius: 12px; padding: 1.1rem 1.2rem; text-decoration: none !important;
  color: inherit !important; transition: transform .12s ease, box-shadow .12s ease;
  background: var(--color-background-secondary, #fafafa);
}
.feature-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(94,53,177,.16); }
.feature-card-icon { width: 38px; height: 38px; border-radius: 9px; display: flex;
  align-items: center; justify-content: center; margin-bottom: .7rem; }
.feature-card-icon svg { width: 22px; height: 22px; }
.icon-blue   { background: #e3f2fd; color: #1565c0; }
.icon-green  { background: #e8f5e9; color: #2e7d32; }
.icon-orange { background: #fff3e0; color: #e65100; }
.icon-purple { background: #ede7f6; color: #5e35b1; }
.feature-card-title { font-weight: 700; margin-bottom: .3rem; }
.feature-card-desc  { font-size: .88rem; opacity: .82; line-height: 1.45; }
/* ---- headings / tables ---- */
.dr-heading { margin-top: 2rem; }
.dr-sub { opacity: .75; margin-top: -.4rem; }
table.metric-table { font-variant-numeric: tabular-nums; }
table.metric-table th { background: #ede7f6; }
```

- [ ] **Step 2: Replace `site/index.rst` body** (keep a `toctree`; cards use plain SVG icons)

```rst
SNNV
====

.. raw:: html

   <div class="hero-banner">
     <h1>SNNV</h1>
     <p>Sound set-based robustness verification for first-to-fire (F2F) Leaky
        Integrate-and-Fire spiking neural networks. The spiking star set separates
        temporal spike patterns from affine propagation, enabling star-set
        reachability without exhaustive latency enumeration.</p>
     <div class="hero-badges">
       <span class="hero-badge">Python 3.10+</span>
       <span class="hero-badge">PyTorch / snnTorch</span>
       <span class="hero-badge">Star-set reachability</span>
       <span class="hero-badge">HiGHS LP</span>
       <span class="hero-badge">MNIST / F-MNIST / CIFAR-10 / GTSRB</span>
     </div>
   </div>

   <div class="feature-grid">
     <a class="feature-card" href="core_idea.html">
       <div class="feature-card-icon icon-blue">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
       </div>
       <div class="feature-card-title">The Core Idea</div>
       <div class="feature-card-desc">Why SNN verification is hard, and the spiking-star insight that makes it tractable.</div>
     </a>
     <a class="feature-card" href="spike_star.html">
       <div class="feature-card-icon icon-purple">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
       </div>
       <div class="feature-card-title">How Spike Star Works</div>
       <div class="feature-card-desc">Star sets, F2F encoding, LIF dynamics, affine propagation, Minkowski sum, adaptive latency splitting.</div>
     </a>
     <a class="feature-card" href="playground.html">
       <div class="feature-card-icon icon-orange">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>
       </div>
       <div class="feature-card-title">Interactive Playground</div>
       <div class="feature-card-desc">Drag an input and an &epsilon; box; watch the latency cells, LIF traces, reachable set, and robustness verdict update live.</div>
     </a>
     <a class="feature-card" href="results.html">
       <div class="feature-card-icon icon-green">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/></svg>
       </div>
       <div class="feature-card-title">Benchmark Results</div>
       <div class="feature-card-desc">Per-case browser over MNIST / Fashion-MNIST / CIFAR-10 / GTSRB, with SMT-baseline comparison.</div>
     </a>
     <a class="feature-card" href="setup.html">
       <div class="feature-card-icon icon-blue">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
       </div>
       <div class="feature-card-title">Getting Started</div>
       <div class="feature-card-desc">Install with uv and run the first-to-fire reachability demo.</div>
     </a>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 1
```

- [ ] **Step 3: Build (warnings OK here)**

Run:
```bash
cd site && python -m sphinx -b html . _build/html
```
Expected: `build succeeded`. (Not `-W`: the cards link to pages that don't exist yet; those are plain HTML `href`s, not toctree refs, so Sphinx does not error. The empty toctree is fine.)

- [ ] **Step 4: Verify hero rendered**

Run:
```bash
grep -c "hero-banner" site/_build/html/index.html
```
Expected: `>= 1`.

- [ ] **Step 5: Commit**

```bash
git add site/_static/custom.css site/index.rst
git commit -m "feat(site): landing page with hero banner and feature cards"
```

---

### Task 3: Core-idea page

**Files:**
- Create: `site/core_idea.rst`
- Modify: `site/index.rst` (add `core_idea` to toctree)

**Interfaces:**
- Consumes: Task 2 CSS.
- Produces: `core_idea.html`.

- [ ] **Step 1: Create `site/core_idea.rst`**

```rst
The Core Idea
=============

The verification challenge
--------------------------

A spiking neural network (SNN) communicates through sparse spike events. In a
first-to-fire (F2F) Leaky Integrate-and-Fire (LIF) network, each neuron
integrates incoming current into a membrane potential, fires a spike when the
potential crosses a threshold, and resets. The network's decision depends on
**which neuron fires first** — that is, on spike *timing*.

This makes robustness verification hard for three reasons:

- **Temporal state.** The output depends on membrane memory accumulated over the
  whole time horizon, not on a single feed-forward pass.
- **Discrete events.** Threshold crossings and resets are non-smooth: a small
  input change can move a spike to a different timestep.
- **Combinatorial latency.** A naive verifier enumerates firing schedules over
  time; the number of schedules grows combinatorially in the horizon and the
  number of perturbed inputs.

Standard neural-network verifiers are built for smooth feed-forward maps and do
not represent this spike-driven temporal structure.

The spiking-star insight
-------------------------

SNNV's contribution is the **spiking star set**: a symbolic representation that
**separates the temporal spike pattern from the affine propagation**.

- The *temporal* part is the discrete firing schedule (which input fires at which
  timestep). The set of possible inputs is partitioned into **latency cells**, one
  per firing schedule.
- The *affine* part is the propagation of the continuous input through the
  network *given a fixed schedule*. With the schedule fixed, membrane integration
  and the linear layers compose into a single affine map, so a convex input set
  maps to a convex output set — a **star set** ``x = V·[1; α], C·α ≤ d``.

Verification then propagates the input set symbolically per cell, combines cells,
and certifies the classification margin. Tight symbolic relaxation plus
**adaptive latency splitting** avoids enumerating every firing schedule while
keeping the certificate sound.

.. note::
   Walk through this decomposition interactively on the
   :doc:`playground` page, and see the per-layer operations in
   :doc:`spike_star`.
```

- [ ] **Step 2: Add to `site/index.rst` toctree** — under the `:maxdepth: 1` line add:

```rst
   core_idea
```

- [ ] **Step 3: Build with `-W`**

Run:
```bash
cd site && python -m sphinx -b html . _build/html -W
```
Expected: `build succeeded`, no warnings; `site/_build/html/core_idea.html` exists.

- [ ] **Step 4: Commit**

```bash
git add site/core_idea.rst site/index.rst
git commit -m "docs(site): core-idea page"
```

---

### Task 4: How-spike-star-works page

**Files:**
- Create: `site/spike_star.rst`
- Modify: `site/index.rst` (add `spike_star` to toctree)

**Interfaces:**
- Consumes: Task 2 CSS.
- Produces: `spike_star.html`.

- [ ] **Step 1: Create `site/spike_star.rst`** (math via MyST/RST math directives)

```rst
How Spike Star Works
====================

This page traces the operations the verifier applies, from input set to
robustness certificate. Source: ``src/snn_decomp/sets/ftf_star_rep.py``,
``star.py``, ``temporal_star.py``, ``EffectiveSynapses.py``.

1. The star set
---------------

A star set is an affine image of a constrained predicate vector:

.. math::

   x = V \cdot [1; \alpha], \qquad C\,\alpha \le d,

where the first column of :math:`V` is the anchor (center), the remaining columns
are generators, and :math:`\alpha` ranges over the polytope :math:`C\alpha \le d`.
A box input is the special case :math:`\alpha \in [-1, 1]^m`.

2. First-to-fire encoding
-------------------------

An input value :math:`v \in [0, 1]` is encoded to a spike time
:math:`t = \lfloor (1 - v)\,T \rfloor` (brighter inputs fire earlier). As the
input set varies, the encoding partitions it into **latency cells**, each with a
fixed firing schedule.

3. LIF dynamics and effective synapses
--------------------------------------

Within a cell the firing schedule is fixed, so the membrane recursion

.. math::

   V[t] = \beta\,V[t-1] + I[t], \qquad I[t] = W\,s[t] + b,

is **affine in the input set**. ``EffectiveSynapses`` supplies
:math:`W\,s[t]` on demand (the weight columns gated by the spikes active at
timestep :math:`t`), so the current at each step is an affine map of the
incoming star.

4. Affine propagation
---------------------

A linear layer maps a star to a star with the constraints unchanged:

.. math::

   y = W x + b \;\Rightarrow\; V_{\text{out}} = [\,b + W V_{:,0}, \; W V_{:,1:}\,],
   \qquad C\alpha \le d \text{ unchanged.}

5. Temporal accumulation (Minkowski sum)
----------------------------------------

The reachable output is accumulated over the horizon by Minkowski sum of the
per-timestep reachable sets, :math:`Z = z_0 \oplus z_1 \oplus \cdots \oplus z_T`,
which preserves every vertex combination.

6. Robust LP bound-solving
--------------------------

Min/max along output directions are computed by linear programs over the
predicate polytope. Small perturbations can make the polytope numerically thin;
``lp_solve.py`` first attempts an exact solve and, on failure, applies a
scale-aware two-sided relaxation. The relaxation only **expands** the feasible
set, so bounds can loosen but never become unsound.

7. Adaptive latency splitting
-----------------------------

Rather than enumerate every firing schedule, the verifier splits the
input-latency region adaptively: it relaxes symbolically when the relaxation is
tight enough and refines (splits) only where needed. Full-depth splitting
recovers the exact latency-level result.

.. note::
   The :doc:`playground` runs steps 2–6 live on a small toy network and shows the
   exact reachable set and margin verdict.
```

- [ ] **Step 2: Add `spike_star` to `site/index.rst` toctree.**

- [ ] **Step 3: Build with `-W`**

Run: `cd site && python -m sphinx -b html . _build/html -W`
Expected: `build succeeded`, no warnings; `spike_star.html` exists.

- [ ] **Step 4: Commit**

```bash
git add site/spike_star.rst site/index.rst
git commit -m "docs(site): how-spike-star-works page"
```

---

### Task 5: Getting-started page

**Files:**
- Create: `site/setup.rst`
- Modify: `site/index.rst` (add `setup` to toctree)

**Interfaces:**
- Produces: `setup.html`.

- [ ] **Step 1: Inspect the real entry points** before writing, so commands are accurate.

Run:
```bash
sed -n '1,30p' "examples/README_ftf_star_rep.md"; ls examples
```
Expected: confirms the demo script name (`examples/ftf_star_rep_demo.py`) and any documented run command. Use the actual command in Step 2; if the README documents a different invocation, use that verbatim.

- [ ] **Step 2: Create `site/setup.rst`**

```rst
Getting Started
===============

Install
-------

.. code-block:: bash

   uv venv
   uv pip install -e .

Run the first-to-fire reachability demo
---------------------------------------

.. code-block:: bash

   python examples/ftf_star_rep_demo.py

This builds a small first-to-fire LIF network, constructs an input star, and
prints the output reachability bounds computed by ``FTFStarRep``.

Reproduce the benchmark table
-----------------------------

.. code-block:: bash

   python experiments/ftf_mlp_benchmark.py

Results are written under ``experiments/outputs/``; the :doc:`results` page
browses a saved run.
```

- [ ] **Step 3: Add `setup` to `site/index.rst` toctree.**

- [ ] **Step 4: Build with `-W`**

Run: `cd site && python -m sphinx -b html . _build/html -W`
Expected: `build succeeded`, no warnings.

- [ ] **Step 5: Commit**

```bash
git add site/setup.rst site/index.rst
git commit -m "docs(site): getting-started page"
```

---

### Task 6: Results-data build script (TDD)

**Files:**
- Create: `scripts/build_results_viz_data.py`
- Create: `tests/test_build_results_viz_data.py`
- Output (generated, committed): `site/_static/results_viz/data/results.json`

**Interfaces:**
- Consumes: `experiments/outputs/table1_uniform_k5_eps005_full_depth.json` and the SMT summaries.
- Produces: a function `build_payload(table1_path: str, smt_summary_paths: list[str]) -> dict` returning
  `{"meta": {"epsilon": float, "k": int, "seed": int, "source": str},
    "datasets": [{"dataset": str, "arch": str, "summary": {...}, "rows": [ {...} ]}],
    "baselines": [{"dataset_key": str, "method": str, ...}]}`,
  and a `main()` that writes `site/_static/results_viz/data/results.json`.
- The per-row dict copies only keys present in: `sample_id, image_idx, label, pred, pixels, choice_counts, n_cases, gap, certified, runtime_s, skipped`. The summary dict copies only keys present in: `n, certified_count, not_robust_count, certified_pct, median_gap, median_time_s, median_cases, max_cases, conclusion`.

- [ ] **Step 1: Write the failing test** — `tests/test_build_results_viz_data.py`

```python
import json
from pathlib import Path
import pytest

from scripts.build_results_viz_data import build_payload

TABLE1 = "experiments/outputs/table1_uniform_k5_eps005_full_depth.json"

ROW_KEYS = {"sample_id", "image_idx", "label", "pred", "pixels",
            "choice_counts", "n_cases", "gap", "certified", "runtime_s", "skipped"}
SUMMARY_KEYS = {"n", "certified_count", "not_robust_count", "certified_pct",
                "median_gap", "median_time_s", "median_cases", "max_cases", "conclusion"}


@pytest.fixture(scope="module")
def payload():
    return build_payload(TABLE1, [])


def test_meta_matches_source(payload):
    src = json.load(open(TABLE1))
    assert payload["meta"]["epsilon"] == src["epsilon"]
    assert payload["meta"]["k"] == src["k"]
    assert payload["meta"]["seed"] == src["seed"]
    assert payload["meta"]["source"].endswith("table1_uniform_k5_eps005_full_depth.json")


def test_all_four_datasets_present(payload):
    names = [d["dataset"] for d in payload["datasets"]]
    assert names == ["MNIST", "Fashion-MNIST", "CIFAR-10", "GTSRB"]


def test_rows_only_contain_known_keys_and_match_source(payload):
    src = json.load(open(TABLE1))
    for out_ds, src_ds in zip(payload["datasets"], src["datasets"]):
        assert len(out_ds["rows"]) == len(src_ds["rows"])
        for out_row, src_row in zip(out_ds["rows"], src_ds["rows"]):
            assert set(out_row).issubset(ROW_KEYS)
            for key in out_row:
                assert out_row[key] == src_row[key]  # verbatim, no invented values


def test_summary_subset_and_verbatim(payload):
    src = json.load(open(TABLE1))
    for out_ds, src_ds in zip(payload["datasets"], src["datasets"]):
        assert set(out_ds["summary"]).issubset(SUMMARY_KEYS)
        for key in out_ds["summary"]:
            assert out_ds["summary"][key] == src_ds["summary"][key]


def test_no_extra_invented_keys_at_top(payload):
    assert set(payload) == {"meta", "datasets", "baselines"}
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_build_results_viz_data.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.build_results_viz_data'` (or import error). If `scripts/` lacks `__init__.py`, create an empty `scripts/__init__.py` so the import resolves.

- [ ] **Step 3: Implement `scripts/build_results_viz_data.py`**

```python
"""Project SNNV benchmark JSON into a compact payload for the results-browser panel.

Copies only fields present in the source files. Never invents values.
Run from the repo root:  python scripts/build_results_viz_data.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

TABLE1_DEFAULT = "experiments/outputs/table1_uniform_k5_eps005_full_depth.json"
OUT_DEFAULT = "site/_static/results_viz/data/results.json"

ROW_KEYS = ["sample_id", "image_idx", "label", "pred", "pixels",
            "choice_counts", "n_cases", "gap", "certified", "runtime_s", "skipped"]
SUMMARY_KEYS = ["n", "certified_count", "not_robust_count", "certified_pct",
                "median_gap", "median_time_s", "median_cases", "max_cases", "conclusion"]
BASELINE_KEYS = ["method", "samples", "resolved", "resolved_pct", "certified",
                 "certified_pct", "counterexample", "timeout", "unknown", "error",
                 "median_runtime_s", "max_runtime_s"]


def _pick(d: dict, keys: list[str]) -> dict:
    return {k: d[k] for k in keys if k in d}


def build_payload(table1_path: str, smt_summary_paths: list[str]) -> dict:
    src = json.load(open(table1_path))
    datasets = []
    for ds in src.get("datasets", []):
        datasets.append({
            "dataset": ds.get("dataset"),
            "arch": ds.get("arch"),
            "summary": _pick(ds.get("summary", {}), SUMMARY_KEYS),
            "rows": [_pick(r, ROW_KEYS) for r in ds.get("rows", [])],
        })

    baselines = []
    for p in smt_summary_paths:
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        dataset_key = Path(p).parts[-3] if len(Path(p).parts) >= 3 else ""
        for row in s.get("summary", []):
            entry = _pick(row, BASELINE_KEYS)
            entry["dataset_key"] = dataset_key
            entry["timeout_s"] = s.get("timeout_s")
            baselines.append(entry)

    return {
        "meta": {
            "epsilon": src.get("epsilon"),
            "k": src.get("k"),
            "seed": src.get("seed"),
            "source": table1_path,
        },
        "datasets": datasets,
        "baselines": baselines,
    }


def discover_smt_summaries(root: str = "experiments/outputs/baselines") -> list[str]:
    return sorted(str(p) for p in Path(root).rglob("smt_baseline_summary.json"))


def main() -> None:
    payload = build_payload(TABLE1_DEFAULT, discover_smt_summaries())
    out = Path(OUT_DEFAULT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    n = sum(len(d["rows"]) for d in payload["datasets"])
    print(f"wrote {out} — {len(payload['datasets'])} datasets, {n} rows, "
          f"{len(payload['baselines'])} baseline entries")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to confirm it passes**

Run: `python -m pytest tests/test_build_results_viz_data.py -q`
Expected: PASS (5 tests).

- [ ] **Step 5: Generate the data file**

Run: `python scripts/build_results_viz_data.py`
Expected: prints `wrote site/_static/results_viz/data/results.json — 4 datasets, 80 rows, N baseline entries`. File exists.

- [ ] **Step 6: Commit**

```bash
git add scripts/build_results_viz_data.py scripts/__init__.py tests/test_build_results_viz_data.py site/_static/results_viz/data/results.json
git commit -m "feat(site): results-viz data build script with projection tests"
```

---

### Task 7: Results-browser panel + page

**Files:**
- Create: `site/_static/results_viz/style.css`
- Create: `site/_static/results_viz/app.js`
- Create: `site/results.rst`
- Modify: `site/index.rst` (add `results` to toctree)

**Interfaces:**
- Consumes: `site/_static/results_viz/data/results.json` (from Task 6).
- Produces: `results.html` with `#snnv-results` populated by `app.js`.

- [ ] **Step 1: Create `site/_static/results_viz/style.css`**

```css
#snnv-results { font-size: .92rem; }
#snnv-results .rv-tabs { display: flex; gap: .4rem; flex-wrap: wrap; margin: 1rem 0 .8rem; }
#snnv-results .rv-tab { padding: .35rem .8rem; border-radius: 999px; cursor: pointer;
  border: 1px solid #d0c4ec; background: #f5f1fb; font-weight: 600; }
#snnv-results .rv-tab.active { background: #5e35b1; color: #fff; border-color: #5e35b1; }
#snnv-results table { width: 100%; border-collapse: collapse; margin: .6rem 0 1.2rem;
  font-variant-numeric: tabular-nums; }
#snnv-results th, #snnv-results td { border-bottom: 1px solid #e7e0f3; padding: .35rem .55rem; text-align: right; }
#snnv-results th:first-child, #snnv-results td:first-child { text-align: left; }
#snnv-results thead th { background: #ede7f6; }
#snnv-results .rv-cases { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px,1fr)); gap: .6rem; }
#snnv-results .rv-case { border: 1px solid #e7e0f3; border-radius: 10px; padding: .6rem .7rem; }
#snnv-results .rv-case.robust  { border-left: 4px solid #2e7d32; }
#snnv-results .rv-case.notrobust { border-left: 4px solid #c62828; }
#snnv-results .rv-badge { font-weight: 700; }
#snnv-results .rv-badge.ok { color: #2e7d32; }
#snnv-results .rv-badge.bad { color: #c62828; }
#snnv-results .rv-kv { display: flex; justify-content: space-between; font-size: .82rem; opacity: .85; }
```

- [ ] **Step 2: Create `site/_static/results_viz/app.js`** (ES module; fetches the JSON relative to the page)

```javascript
const root = document.getElementById("snnv-results");

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
const fmt = (x, d = 3) => (typeof x === "number" ? x.toFixed(d) : "—");

function summaryTable(datasets, meta) {
  const t = el("table");
  t.innerHTML = `<caption style="text-align:left;opacity:.7">
    &epsilon;=${meta.epsilon}, k=${meta.k}, seed=${meta.seed} —
    source <code>${meta.source}</code></caption>
    <thead><tr><th>dataset</th><th>arch</th><th>n</th><th>certified %</th>
    <th>not robust</th><th>median gap</th><th>median time (s)</th><th>conclusion</th></tr></thead>`;
  const tb = el("tbody");
  for (const d of datasets) {
    const s = d.summary || {};
    const tr = el("tr");
    tr.innerHTML = `<td>${d.dataset}</td><td>${d.arch ?? "—"}</td><td>${s.n ?? "—"}</td>
      <td>${fmt(s.certified_pct, 1)}</td><td>${s.not_robust_count ?? "—"}</td>
      <td>${fmt(s.median_gap, 1)}</td><td>${fmt(s.median_time_s, 4)}</td>
      <td>${s.conclusion ?? "—"}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  return t;
}

function baselineTable(baselines) {
  if (!baselines || !baselines.length) return el("p", null, "");
  const wrap = el("div");
  wrap.appendChild(el("h3", null, "SMT-baseline comparison"));
  const t = el("table");
  t.innerHTML = `<thead><tr><th>dataset</th><th>method</th><th>samples</th>
    <th>resolved</th><th>certified</th><th>timeout</th><th>median runtime (s)</th></tr></thead>`;
  const tb = el("tbody");
  for (const b of baselines) {
    const tr = el("tr");
    tr.innerHTML = `<td>${b.dataset_key ?? "—"}</td><td>${b.method ?? "—"}</td>
      <td>${b.samples ?? "—"}</td><td>${b.resolved ?? "—"}</td><td>${b.certified ?? "—"}</td>
      <td>${b.timeout ?? "—"}</td><td>${fmt(b.median_runtime_s, 3)}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  wrap.appendChild(t);
  return wrap;
}

function caseCard(ds, row) {
  const robust = row.certified === true;
  const c = el("div", "rv-case " + (robust ? "robust" : "notrobust"));
  c.id = `${ds.dataset}.${row.sample_id}`;
  const ok = row.pred === row.label;
  c.innerHTML = `
    <div class="rv-kv"><span>#${row.sample_id} (img ${row.image_idx})</span>
      <span class="rv-badge ${robust ? "ok" : "bad"}">${robust ? "✓ certified" : "✗ not robust"}</span></div>
    <div class="rv-kv"><span>label ${row.label} / pred ${row.pred}</span><span>${ok ? "✓" : "✗"}</span></div>
    <div class="rv-kv"><span>latency cells</span><span>${row.n_cases ?? "—"}</span></div>
    <div class="rv-kv"><span>gap</span><span>${fmt(row.gap, 1)}</span></div>
    <div class="rv-kv"><span>runtime (s)</span><span>${fmt(row.runtime_s, 4)}</span></div>
    <div class="rv-kv"><span>pixels</span><span>${(row.pixels || []).join(", ")}</span></div>`;
  return c;
}

function renderCases(container, ds) {
  container.innerHTML = "";
  const grid = el("div", "rv-cases");
  for (const row of ds.rows) grid.appendChild(caseCard(ds, row));
  container.appendChild(grid);
}

async function main() {
  if (!root) return;
  const data = await fetch("_static/results_viz/data/results.json").then(r => r.json());
  root.appendChild(summaryTable(data.datasets, data.meta));
  root.appendChild(baselineTable(data.baselines));

  const tabs = el("div", "rv-tabs");
  const casePane = el("div");
  data.datasets.forEach((ds, i) => {
    const tab = el("div", "rv-tab" + (i === 0 ? " active" : ""), ds.dataset);
    tab.onclick = () => {
      [...tabs.children].forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      renderCases(casePane, ds);
    };
    tabs.appendChild(tab);
  });
  root.appendChild(tabs);
  root.appendChild(casePane);
  if (data.datasets[0]) renderCases(casePane, data.datasets[0]);

  if (location.hash) {
    const target = document.getElementById(location.hash.slice(1));
    if (target) target.scrollIntoView();
  }
}
main();
```

- [ ] **Step 3: Create `site/results.rst`**

```rst
Benchmark Results
=================

Per-case browser over the saved run
``experiments/outputs/table1_uniform_k5_eps005_full_depth.json`` (uniform
non-background pixels, :math:`\epsilon = 0.05`, :math:`k = 5`, seed 0).
Regenerate the panel data with:

.. code-block:: bash

   python scripts/build_results_viz_data.py

.. raw:: html

   <link rel="stylesheet" href="_static/results_viz/style.css" />
   <div id="snnv-results"></div>
   <script type="module" src="_static/results_viz/app.js"></script>
```

- [ ] **Step 4: Add `results` to `site/index.rst` toctree.**

- [ ] **Step 5: Build and verify the panel mounts**

Run:
```bash
cd site && python -m sphinx -b html . _build/html -W && grep -c "snnv-results" _build/html/results.html
```
Expected: `build succeeded`, no warnings, grep `>= 1`. (Live `fetch` runs only in a browser; rendering is verified manually in Step 6.)

- [ ] **Step 6: Manual smoke check**

Run: `python -m http.server -d site/_build/html 8000` then open `http://localhost:8000/results.html`.
Expected: summary table with 4 datasets, dataset tabs, 20 case cards per tab; clicking a tab swaps the cases. Stop the server.

- [ ] **Step 7: Commit**

```bash
git add site/_static/results_viz/style.css site/_static/results_viz/app.js site/results.rst site/index.rst
git commit -m "feat(site): results-browser panel and page"
```

---

### Task 8: Playground verifier core (TDD, pure JS module)

**Files:**
- Create: `site/_static/spikestar_playground/spikestar_core.mjs`
- Create: `site/_static/spikestar_playground/spikestar_core.test.mjs`

**Interfaces:**
- Produces (all exported from `spikestar_core.mjs`):
  - `NET` — `{T, beta, W1:number[4][2], b1:number[4], W2:number[2][4], b2:number[2]}` (fixed toy weights).
  - `latencyOf(v: number, T: number) -> number` — firing timestep `clamp(floor((1-v)*T),0,T-1)`.
  - `cellAffine(k1: number, k2: number) -> {A:number[2][2], g:number[2]}` — the per-cell affine map `y = A·v + g`.
  - `outputAt(v: [number,number]) -> [number,number]` — exact output scores at a single input.
  - `latencyCells(c: [number,number], eps: number) -> Array<{lo:[number,number], hi:[number,number], k:[number,number]}>` — the input box split into latency cells (clipped to `[0,1]^2`).
  - `verify(c: [number,number], eps: number) -> {pred:number, robust:boolean, margin:number, cells:[...], reach:Array<number[][]>}` where `reach` is, per cell, the 4 output-corner points (the parallelogram vertices).

- [ ] **Step 1: Write the failing test** — `spikestar_core.test.mjs`

```javascript
import assert from "node:assert";
import { NET, latencyOf, outputAt, verify } from "./spikestar_core.mjs";

// latency encoding boundaries for T=5: v in {.2,.4,.6,.8} are cell edges
assert.equal(latencyOf(1.0, 5), 0);
assert.equal(latencyOf(0.0, 5), 4);
assert.equal(latencyOf(0.5, 5), 2);

// outputAt returns a 2-vector
const y = outputAt([0.5, 0.5]);
assert.equal(y.length, 2);

// verify against brute-force sampling: a robust verdict must never be contradicted
function bruteForceArgmaxSet(c, eps, n = 41) {
  const preds = new Set();
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v0 = Math.min(1, Math.max(0, c[0] - eps + (2 * eps * i) / (n - 1)));
      const v1 = Math.min(1, Math.max(0, c[1] - eps + (2 * eps * j) / (n - 1)));
      const o = outputAt([v0, v1]);
      preds.add(o[0] >= o[1] ? 0 : 1);
    }
  }
  return preds;
}

let robustCount = 0, soundnessOk = true;
for (const c of [[0.3,0.3],[0.5,0.5],[0.7,0.4],[0.25,0.75],[0.9,0.1],[0.5,0.85]]) {
  for (const eps of [0.02, 0.05, 0.12]) {
    const r = verify(c, eps);
    const bf = bruteForceArgmaxSet(c, eps);
    if (r.robust) {
      robustCount++;
      // robust => brute force sees only the predicted class
      if (!(bf.size === 1 && bf.has(r.pred))) soundnessOk = false;
    }
  }
}
assert.ok(robustCount > 0, "expected at least one robust verdict across the grid");
assert.ok(soundnessOk, "robust verdict contradicted by a sampled point (UNSOUND)");

console.log("spikestar_core: all assertions passed");
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `node site/_static/spikestar_playground/spikestar_core.test.mjs`
Expected: FAIL — `Cannot find module ... spikestar_core.mjs` (file not created yet).

- [ ] **Step 3: Implement `spikestar_core.mjs`**

```javascript
// Faithful 2-input toy of the spike-star decomposition.
// Temporal part: first-to-fire latency cells. Affine part: per-cell star map.
// Output readout is a single linear layer (documented simplification: no
// hidden-spike case split), so the toy verifier is exact (sound + complete).

export const NET = {
  T: 5,
  beta: 0.9,
  // 4 hidden units x 2 inputs
  W1: [[ 1.4, -0.6],
       [-0.5,  1.3],
       [ 0.9,  0.8],
       [-1.1, -0.7]],
  b1: [0.05, -0.1, 0.0, 0.15],
  // 2 outputs x 4 hidden
  W2: [[ 1.2, -0.9,  0.7, -0.4],
       [-1.0,  1.1, -0.5,  0.6]],
  b2: [0.1, -0.1],
};

const clamp01 = (x) => Math.min(1, Math.max(0, x));

export function latencyOf(v, T = NET.T) {
  const k = Math.floor((1 - v) * T);
  return Math.min(T - 1, Math.max(0, k));
}

// hidden pre-activation gradient wrt input i for a fixed firing schedule:
//   contribution of input i = beta^{(T-1-k_i)} * W1[:,i] * v_i
// hidden = Mh * v + b1 ;  y = W2 * hidden + b2 = A * v + g
export function cellAffine(k1, k2) {
  const { T, beta, W1, b1, W2, b2 } = NET;
  const w = [Math.pow(beta, T - 1 - k1), Math.pow(beta, T - 1 - k2)];
  // Mh[h][i] = w[i] * W1[h][i]   (4x2)
  const Mh = W1.map((row) => [w[0] * row[0], w[1] * row[1]]);
  // A[o][i] = sum_h W2[o][h] * Mh[h][i]  (2x2)
  const A = W2.map((wrow) => [
    wrow.reduce((s, wv, h) => s + wv * Mh[h][0], 0),
    wrow.reduce((s, wv, h) => s + wv * Mh[h][1], 0),
  ]);
  // g[o] = sum_h W2[o][h] * b1[h] + b2[o]
  const g = W2.map((wrow, o) => wrow.reduce((s, wv, h) => s + wv * b1[h], 0) + b2[o]);
  return { A, g };
}

export function outputAt(v) {
  const { A, g } = cellAffine(latencyOf(v[0]), latencyOf(v[1]));
  return [A[0][0] * v[0] + A[0][1] * v[1] + g[0],
          A[1][0] * v[0] + A[1][1] * v[1] + g[1]];
}

// boundaries where (1-v)*T is integer, within [lo,hi]
function splitPoints(lo, hi, T = NET.T) {
  const pts = [lo, hi];
  for (let m = 1; m < T; m++) {
    const v = 1 - m / T;
    if (v > lo + 1e-12 && v < hi - 1e-12) pts.push(v);
  }
  return [...new Set(pts)].sort((a, b) => a - b);
}

export function latencyCells(c, eps) {
  const lo0 = clamp01(c[0] - eps), hi0 = clamp01(c[0] + eps);
  const lo1 = clamp01(c[1] - eps), hi1 = clamp01(c[1] + eps);
  const xs = splitPoints(lo0, hi0), ys = splitPoints(lo1, hi1);
  const cells = [];
  for (let i = 0; i < xs.length - 1; i++) {
    for (let j = 0; j < ys.length - 1; j++) {
      const lo = [xs[i], ys[j]], hi = [xs[i + 1], ys[j + 1]];
      const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
      cells.push({ lo, hi, k: [latencyOf(mid[0]), latencyOf(mid[1])] });
    }
  }
  return cells;
}

function affineApply(A, g, v) {
  return [A[0][0] * v[0] + A[0][1] * v[1] + g[0],
          A[1][0] * v[0] + A[1][1] * v[1] + g[1]];
}

export function verify(c, eps) {
  const pred = (() => { const o = outputAt(c); return o[0] >= o[1] ? 0 : 1; })();
  const other = 1 - pred;
  const cells = latencyCells(c, eps);
  const reach = [];
  let margin = Infinity;
  for (const cell of cells) {
    const { A, g } = cellAffine(cell.k[0], cell.k[1]);
    const corners = [
      [cell.lo[0], cell.lo[1]], [cell.hi[0], cell.lo[1]],
      [cell.hi[0], cell.hi[1]], [cell.lo[0], cell.hi[1]],
    ];
    const ys = corners.map((v) => affineApply(A, g, v));
    reach.push(ys);
    // margin of predicted class over the other, linear => min at a corner
    for (const y of ys) margin = Math.min(margin, y[pred] - y[other]);
  }
  return { pred, robust: margin > 0, margin, cells, reach };
}
```

- [ ] **Step 4: Run the test to confirm it passes**

Run: `node site/_static/spikestar_playground/spikestar_core.test.mjs`
Expected: prints `spikestar_core: all assertions passed`, exit 0.

> If `robustCount > 0` fails (all sampled centers happen to be non-robust) or soundness fails, adjust the `NET` weights/biases — keep the same shapes — and re-run until both robust and non-robust verdicts occur and no robust verdict is contradicted. The soundness assertion is the invariant that must hold.

- [ ] **Step 5: Commit**

```bash
git add site/_static/spikestar_playground/spikestar_core.mjs site/_static/spikestar_playground/spikestar_core.test.mjs
git commit -m "feat(site): spike-star toy verifier core with soundness test"
```

---

### Task 9: Playground UI + page

**Files:**
- Create: `site/_static/spikestar_playground/style.css`
- Create: `site/_static/spikestar_playground/app.js`
- Create: `site/playground.rst`
- Modify: `site/index.rst` (add `playground` to toctree)

**Interfaces:**
- Consumes: `spikestar_core.mjs` (`NET, latencyOf, verify`) from Task 8.
- Produces: `playground.html` with `#snnv-playground` driving three linked canvases + verdict.

- [ ] **Step 1: Create `site/_static/spikestar_playground/style.css`**

```css
#snnv-playground { font-size: .9rem; }
#snnv-playground .pg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px,1fr));
  gap: 1rem; align-items: start; }
#snnv-playground .pg-panel { border: 1px solid #e7e0f3; border-radius: 10px; padding: .7rem; }
#snnv-playground .pg-panel h4 { margin: 0 0 .5rem; font-size: .85rem; text-transform: uppercase;
  letter-spacing: .04em; opacity: .7; }
#snnv-playground canvas { width: 100%; height: auto; touch-action: none; display: block; }
#snnv-playground .pg-controls { display: flex; align-items: center; gap: .8rem; margin: .6rem 0; }
#snnv-playground .pg-verdict { font-weight: 700; padding: .3rem .7rem; border-radius: 8px; display: inline-block; }
#snnv-playground .pg-verdict.ok  { background: #e8f5e9; color: #2e7d32; }
#snnv-playground .pg-verdict.bad { background: #ffebee; color: #c62828; }
#snnv-playground .pg-note { font-size: .82rem; opacity: .75; margin-top: .8rem; }
```

- [ ] **Step 2: Create `site/_static/spikestar_playground/app.js`** (ES module; imports the core)

```javascript
import { NET, latencyOf, verify } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");
const S = 260;            // canvas pixel size
let center = [0.45, 0.55];
let eps = 0.08;

function setup() {
  root.innerHTML = `
    <div class="pg-controls">
      <label>&epsilon; <input id="pg-eps" type="range" min="0.01" max="0.2" step="0.005" value="${eps}"></label>
      <span id="pg-verdict" class="pg-verdict">—</span>
    </div>
    <div class="pg-grid">
      <div class="pg-panel"><h4>Input box &amp; latency cells</h4>
        <canvas id="pg-input" width="${S}" height="${S}"></canvas></div>
      <div class="pg-panel"><h4>LIF membrane traces (cell at center)</h4>
        <canvas id="pg-lif" width="${S}" height="${S}"></canvas></div>
      <div class="pg-panel"><h4>Output reachable set</h4>
        <canvas id="pg-output" width="${S}" height="${S}"></canvas></div>
    </div>
    <p class="pg-note">A faithful 2-input toy of the spike-star decomposition:
      latency cells are the temporal spike pattern; each cell maps to a
      parallelogram by the affine star map; the verdict is exact for this toy
      (sound and complete). This is an illustration, not the paper's models —
      see <a href="spike_star.html">How Spike Star Works</a>.</p>`;
  const cv = root.querySelector("#pg-input");
  const drag = (ev) => {
    const r = cv.getBoundingClientRect();
    const px = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
    const py = (ev.touches ? ev.touches[0].clientY : ev.clientY) - r.top;
    center = [Math.min(1, Math.max(0, px / r.width)),
              Math.min(1, Math.max(0, 1 - py / r.height))];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); drag(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) drag(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
}

// --- input panel: [0,1]^2, y up; latency grid + eps box + center dot
function drawInput(res) {
  const ctx = root.querySelector("#pg-input").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const X = (v) => v * S, Y = (v) => (1 - v) * S;
  ctx.strokeStyle = "#eee";
  for (let m = 1; m < NET.T; m++) {                    // latency boundaries
    const v = 1 - m / NET.T;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), S); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(S, Y(v)); ctx.stroke();
  }
  for (const cell of res.cells) {                      // cells in the eps box
    ctx.fillStyle = "rgba(94,53,177,.10)";
    ctx.fillRect(X(cell.lo[0]), Y(cell.hi[1]),
                 X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
    ctx.strokeStyle = "rgba(94,53,177,.5)";
    ctx.strokeRect(X(cell.lo[0]), Y(cell.hi[1]),
                   X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
  }
  ctx.fillStyle = "#5e35b1";
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 4, 0, 7); ctx.fill();
}

// --- LIF panel: membrane V_h[t] for the 4 hidden units at the center's schedule
function drawLif() {
  const ctx = root.querySelector("#pg-lif").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const { T, beta, W1, b1 } = NET;
  const k = [latencyOf(center[0]), latencyOf(center[1])];
  const traces = W1.map((row, h) => {                  // V[t] per hidden unit
    const V = []; let v = 0;
    for (let t = 0; t < T; t++) {
      let I = b1[h];
      if (t === k[0]) I += row[0] * center[0];
      if (t === k[1]) I += row[1] * center[1];
      v = beta * v + I; V.push(v);
    }
    return V;
  });
  const all = traces.flat();
  const lo = Math.min(-1, ...all), hi = Math.max(1, ...all);
  const X = (t) => 20 + (t / (T - 1)) * (S - 30);
  const Y = (val) => S - 15 - ((val - lo) / (hi - lo)) * (S - 30);
  ctx.strokeStyle = "#bbb"; ctx.beginPath(); ctx.moveTo(20, Y(0)); ctx.lineTo(S - 10, Y(0)); ctx.stroke();
  const colors = ["#5e35b1", "#1565c0", "#2e7d32", "#e65100"];
  traces.forEach((V, h) => {
    ctx.strokeStyle = colors[h]; ctx.beginPath();
    V.forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke();
  });
}

// --- output panel: reachable parallelograms + decision boundary + verdict color
function drawOutput(res) {
  const ctx = root.querySelector("#pg-output").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const pts = res.reach.flat();
  let lo = -2, hi = 2;
  for (const p of pts) { lo = Math.min(lo, p[0], p[1]); hi = Math.max(hi, p[0], p[1]); }
  const pad = (hi - lo) * 0.1; lo -= pad; hi += pad;
  const X = (y0) => ((y0 - lo) / (hi - lo)) * S;
  const Y = (y1) => (1 - (y1 - lo) / (hi - lo)) * S;
  ctx.strokeStyle = "#ccc"; ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.stroke();
  ctx.fillStyle = res.robust ? "rgba(46,125,50,.18)" : "rgba(198,40,40,.18)";
  ctx.strokeStyle = res.robust ? "#2e7d32" : "#c62828";
  for (const quad of res.reach) {
    ctx.beginPath();
    quad.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
}

function render() {
  const res = verify(center, eps);
  drawInput(res); drawLif(); drawOutput(res);
  const v = root.querySelector("#pg-verdict");
  v.className = "pg-verdict " + (res.robust ? "ok" : "bad");
  v.textContent = res.robust
    ? `✓ robust — class ${res.pred}, margin ${res.margin.toFixed(3)}`
    : `✗ not robust — margin ${res.margin.toFixed(3)}`;
}

if (root) { setup(); render(); }
```

- [ ] **Step 3: Create `site/playground.rst`**

```rst
Interactive Playground
=======================

Drag the input point and adjust :math:`\epsilon`. The panel runs the
spike-star decomposition live on a small first-to-fire LIF **toy** network: the
input box is split into latency cells (the temporal spike pattern), each cell is
propagated by its affine star map to a parallelogram in the output plane, and the
classification margin is certified over the union.

.. raw:: html

   <link rel="stylesheet" href="_static/spikestar_playground/style.css" />
   <div id="snnv-playground"></div>
   <script type="module" src="_static/spikestar_playground/app.js"></script>
```

- [ ] **Step 4: Add `playground` to `site/index.rst` toctree.**

- [ ] **Step 5: Build and verify mount**

Run:
```bash
cd site && python -m sphinx -b html . _build/html -W && grep -c "snnv-playground" _build/html/playground.html
```
Expected: `build succeeded`, no warnings, grep `>= 1`.

- [ ] **Step 6: Manual smoke check**

Run: `python -m http.server -d site/_build/html 8000`, open `http://localhost:8000/playground.html`.
Expected: three panels render; dragging the dot and moving the ε slider updates the latency grid, LIF traces, output parallelograms, and the verdict badge; verdict flips between robust/not-robust in different regions. Stop the server.

- [ ] **Step 7: Commit**

```bash
git add site/_static/spikestar_playground/style.css site/_static/spikestar_playground/app.js site/playground.rst site/index.rst
git commit -m "feat(site): interactive spike-star playground panel and page"
```

---

### Task 10: Final integration, full build, honesty checklist

**Files:**
- Modify: `site/index.rst` (only if toctree ordering needs a cleanup pass)
- Create: `site/README.md`

**Interfaces:**
- Consumes: all prior tasks.

- [ ] **Step 1: Full clean build with warnings-as-errors**

Run:
```bash
rm -rf site/_build && cd site && python -m sphinx -b html . _build/html -W
```
Expected: `build succeeded`, zero warnings.

- [ ] **Step 2: Verify all pages and both panels are present**

Run:
```bash
cd site && for f in index core_idea spike_star playground results setup; do test -f _build/html/$f.html && echo "ok $f"; done
grep -l "snnv-playground" _build/html/playground.html && grep -l "snnv-results" _build/html/results.html
```
Expected: `ok` for all six pages; both greps match.

- [ ] **Step 3: Re-run the JS soundness test and the data-projection test** (regression gate)

Run:
```bash
node site/_static/spikestar_playground/spikestar_core.test.mjs
python -m pytest tests/test_build_results_viz_data.py -q
```
Expected: both pass.

- [ ] **Step 4: Honesty checklist** — verify each item, fix if violated:
  - Playground page + caption label it a toy distinct from the paper models. (`grep -i toy site/playground.rst site/_static/spikestar_playground/app.js`)
  - `results.json` is a pure projection: re-run `python scripts/build_results_viz_data.py` and confirm `git diff --stat` shows no change (idempotent), and the projection tests pass.
  - Results page cites the source run file and the regenerate command. (`grep table1_uniform site/results.rst`)
  - No banned filler in the new prose. (`grep -niE "moreover|furthermore|leveraging|cutting-edge|seamlessly|holistic|paradigm" site/*.rst` → no matches)

- [ ] **Step 5: Create `site/README.md`** (build instructions)

```markdown
# SNNV illustration site

Sphinx site explaining SNNV: the core idea, how the spiking-star representation
works, an interactive playground, and a benchmark results browser.

## Build

    cd site
    pip install -r requirements.txt
    python ../scripts/build_results_viz_data.py   # refresh results panel data
    python -m sphinx -b html . _build/html
    open _build/html/index.html

## Tests

    node _static/spikestar_playground/spikestar_core.test.mjs   # playground soundness
    pytest ../tests/test_build_results_viz_data.py              # results-data projection
```

- [ ] **Step 6: Commit**

```bash
git add site/README.md site/index.rst
git commit -m "docs(site): build README, final integration pass"
```

---

## Self-Review

**Spec coverage:**
- §2 stack/pages → Tasks 1–5, 7, 9 (all six pages + conf + CSS). ✓
- §3 playground (full multi-cell partition, exact verdict, brute-force validation, toy label) → Tasks 8 (core + soundness test) and 9 (UI + label). ✓
- §4 results browser (real-data projection, 4 datasets, SMT comparison, deep-link) → Tasks 6 (script + tests) and 7 (panel + page). ✓
- §5 styling (ported CSS, indigo, namespaced panel styles) → Task 2 + per-panel `style.css`. ✓
- §7 build/deploy → Task 10 README + full build. ✓
- §8 honesty checklist → Task 10 Step 4. ✓

**Placeholder scan:** No TBD/TODO; all code blocks are complete. Task 8 Step 4 note is a tuning instruction with a concrete invariant (soundness), not a placeholder. ✓

**Type consistency:** `verify()` returns `{pred, robust, margin, cells, reach}` in Task 8 and is consumed with exactly those fields in Task 9 (`res.robust`, `res.margin`, `res.pred`, `res.cells`, `res.reach`). `latencyOf`, `NET` used consistently. `build_payload(table1_path, smt_summary_paths)` signature matches between Task 6 test and implementation. Results JSON shape (`meta/datasets/baselines`, row keys) matches between Task 6 producer and Task 7 consumer. ✓
