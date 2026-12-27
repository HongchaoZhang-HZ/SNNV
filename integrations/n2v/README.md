# N2V Box adapter for SNNV

This experimental adapter lets SNNV verify a selected-pixel perturbation represented by an N2V `Box`. SNNV performs the verification.

- `input_box(image, pixel_indices, epsilon)` builds the clipped bounds as two float64 columns using `snnv.encoding.make_bounds`.
- `verify_box` checks both columns for exact numerical equality with the bounds derived from those inputs. It returns the complete `snnv.verify` result.

Supply the nominal image, ordered pixel indices and radius explicitly. Clipping can move `box.center` away from the nominal image, and a box does not record the split order. Arbitrary boxes and other set types are unsupported.

The adapter uses two private SNNV validators, `_as_image_flat` and `_as_pixel_indices`. Check their signatures before transferring this component.

## Offline example

Run from the repository root with `snnv` and `n2v` importable. This example uses an untrained model to check the interface.

```python
import numpy as np
import torch
from snnv import F2FMLP
from integrations.n2v.snnv_box import input_box, verify_box

with torch.random.fork_rng(devices=[]):
    torch.manual_seed(7)
    model = F2FMLP(input_size=6, hidden_size=4, num_classes=3, num_steps=6)
model.eval()

image = np.array([0.8, 0.5, 0.2, 0.9, 0.1, 0.6])
box = input_box(image, [0, 1, 3], 0.1)
print(verify_box(model, box, image=image, pixel_indices=[0, 1, 3], epsilon=0.1))
```

A positive gap certifies prediction stability. A nonpositive gap is inconclusive. Accuracy is a separate question.

Run the tests with `python -m pytest integrations/n2v/test_snnv_box.py`.
