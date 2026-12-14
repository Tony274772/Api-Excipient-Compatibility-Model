"""A flat-input view of the trained `dmpnn__x_maccs` model, for SHAP.

`PGBCompatibilityModel.forward` takes a batch dictionary and runs the frozen D-MPNN itself.
SHAP needs one differentiable function of one tensor, so `FlatDMPNNMaccsWrapper` takes the flat
vector described in `features.py` and reproduces the rest of the forward pass exactly:

    towers(struct, primary placeholder, secondary MACCS, descriptors, salt, flags) -> h
    head(h_api, h_exc, prior, api_flags, exc_flags, mech) -> logit

The structural columns are the cross-attended vectors the model itself produced for that pair, so
the wrapper is not an approximation of the model: `check_fidelity` asserts that it returns the
same logits as `model(batch)` to within 1e-4 before any SHAP value is computed.
"""

import torch
import torch.nn as nn


class FlatDMPNNMaccsWrapper(nn.Module):
    def __init__(self, model, sl, has_secondary=True):
        """sl: the group -> (start, stop) mapping from features.slices()."""
        super().__init__()
        self.model = model
        self.sl = sl
        self.has_secondary = has_secondary

    def _split(self, x):
        g = {k: x[:, a:b] for k, (a, b) in self.sl.items()}
        return g

    def forward(self, x):
        g = self._split(x)
        b = x.shape[0]
        dev, dt = x.device, x.dtype
        primary = torch.zeros(b, 1, device=dev, dtype=dt)       # placeholder; tower has no primary
        prim_avail = torch.ones(b, device=dev, dtype=dt)        # accepted and ignored by the tower

        h_api = self.model.api_tower(g["dmpnn_api"], primary, prim_avail,
                                     g["maccs_api"] if self.has_secondary else None,
                                     g["desc_api"], g["salt_api"], g["flags_api"])
        h_exc = self.model.exc_tower(g["dmpnn_exc"], primary, prim_avail,
                                     g["maccs_exc"] if self.has_secondary else None,
                                     g["desc_exc"], g["salt_exc"], g["flags_exc"])
        z = self.model.head(h_api, h_exc, g["prior"], g["flags_api"], g["flags_exc"], g["mech"])
        # shap.GradientExplainer indexes outputs as [batch, output], so keep a trailing axis
        return z.unsqueeze(-1) if z.dim() == 1 else z


@torch.no_grad()
def check_fidelity(wrapper, X, reference_logits, tol=1e-4, batch_size=64):
    """max |wrapper(X) - model(batch)| over the rows, and whether it is inside tol."""
    out = []
    for s in range(0, len(X), batch_size):
        out.append(wrapper(X[s:s + batch_size]).reshape(-1).detach().cpu())
    got = torch.cat(out)
    ref = reference_logits.reshape(-1).detach().cpu()
    diff = float((got - ref).abs().max())
    return diff, diff <= tol
