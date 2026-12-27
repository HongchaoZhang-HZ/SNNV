"""snnv — robustness verification of first-to-fire (F2F) spiking neural networks.

Typical use: train (or load) an :class:`F2FMLP`, then certify one normalized
image against an ``L-inf`` perturbation of explicitly chosen pixels::

    import torch
    from snnv import F2FMLP, verify

    model = F2FMLP(input_size=784, hidden_size=64, num_classes=10, num_steps=10)
    model.load_state_dict(torch.load("ftf_mlp_checkpoint.pt")["model_state_dict"])
    model.eval()

    result = verify(model, image, pixel_indices=[350, 351, 378], epsilon=0.05)
    print(result["prediction"], result["certified"],
          result["gap"], result["depth_reached"])

``result["prediction"]`` is the class predicted for the *unperturbed* image and
is the reference class the certificate is about: ``certified`` means no allowed
perturbation can change that prediction.  Whether the prediction is *correct* is
a separate question — pass ``true_label=`` to get ``correct`` reported
alongside, without it ever influencing the certificate.

This namespace stays deliberately small.  Everything else — the encoding
helpers, the LP builders and the solver wrappers — keeps living in the
submodules (:mod:`snnv.encoding`, :mod:`snnv.relaxation`, :mod:`snnv.lp`,
:mod:`snnv.lp_solve`, :mod:`snnv.verifier`) and is imported from there.

Only numpy/scipy/torch/snntorch are needed; the dataset and plotting
dependencies belong to the experiments, not to this package.  Verification runs
on the CPU: keep the model and the image on the CPU.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _version

from .encoding import select_pixels
from .model import F2FMLP
from .verifier import predict, verify

try:
    __version__ = _version("snnv")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.1.0"

__all__ = [
    "F2FMLP",
    "predict",
    "select_pixels",
    "verify",
    "__version__",
]
