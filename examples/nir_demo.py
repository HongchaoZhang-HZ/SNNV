"""End-to-end NIR interop demo for SNNV.

    SNNV F2F model  --to_nir-->  model.nir  --from_nir-->  SNNContainer  --verify-->

Shows that export and import are inverses (beta/threshold/weights round-trip), that
the imported network runs, and that it plugs into the reachability verifier.

Run from the repo root (needs the `nir` extra):  python examples/nir_demo.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import nir  # noqa: F401
except ImportError:
    sys.exit("This demo needs the NIR extra:  uv pip install nir nirtorch")

import snntorch as snn
from snn_decomp.nir_export import write_nir
from snn_decomp.nir_import import from_nir
from snn_decomp.sets import Star
from snn_decomp.sets.ftf_star_rep import FTFStarRep

torch.manual_seed(0)
DT, T = 1e-4, 8

# 1. A small first-to-fire LIF MLP (3 -> 4 -> 2), the SNNV-verifiable type.
beta, vth = 0.9, 1.0
model = nn.Sequential(
    nn.Linear(3, 4), snn.Leaky(beta=beta, threshold=vth),
    nn.Linear(4, 2), snn.Leaky(beta=beta, threshold=vth),
)
with torch.no_grad():  # scale up so the toy net actually fires under F2F (non-trivial verdict)
    model[0].weight.mul_(4.0); model[2].weight.mul_(4.0)
W1 = model[0].weight.detach().numpy().copy()

# 2. Export to a NIR graph + .nir file.
path = "/tmp/snnv_demo.nir"
graph = write_nir(model, path, dt=DT, time_steps=T)
print("== exported NIR graph ==")
for k, node in graph.nodes.items():
    print(f"   {k}: {type(node).__name__}")
print("   metadata:", {k: graph.metadata[k] for k in ("encoding_scheme", "decode", "dt", "time_steps")})

# 3. Re-import from the .nir file into SNNV.
container = from_nir(path, dt=DT, time_steps=T)
leaky = [i for i in container.layer_registry.values() if i["type"] == "Leaky"]
linear = [i for i in container.layer_registry.values() if i["type"] == "Linear"]
print("\n== re-imported into SNNContainer ==")
print(f"   layers: {len(linear)} Linear + {len(leaky)} Leaky")
print(f"   recovered beta={leaky[0]['params']['beta']:.4f} (orig {beta}), "
      f"threshold={leaky[0]['params']['threshold']:.3f} (orig {vth})")
ok = np.allclose(linear[0]["params"]["weight"].cpu().numpy(), W1, atol=1e-5)
print(f"   weights match original: {ok}  <- export/import is an identity round-trip")

# 4. Verify the re-imported model: reachability over an L-inf input box.
anchor = np.array([0.6, 0.4, 0.7]); eps = 0.05
out = FTFStarRep(container, Star.from_bounds(anchor - eps, anchor + eps),
                 verbose=False).compute_reachability()
print("\n== verification (reachable output-score bounds) ==")
print(f"   lower = {np.round(np.asarray(out.state_lb), 3)}")
print(f"   upper = {np.round(np.asarray(out.state_ub), 3)}")
print("\n(Note: NIR carries the network only; SNNV re-imposes the F2F encode/decode.)")
