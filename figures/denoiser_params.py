# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S2: exact parameter counts of the three modality denoisers as designed.
#   input = merged cell vector (noisy value where missing, observed value where present)
#         + mask + context (E1 only: 4 neighbouring windows, values and masks)
#         + 64-d sinusoidal time embedding + 16-d mask-type embedding
#   body  = input layer, 2 residual hidden layers of width h, output layer (epsilon)
# Usage: python3 denoiser_params.py <out.json>
import json
import math
import sys

import torch
import torch.nn as nn

T_DIM, C_DIM, N_TYPES = 64, 16, 16
DESIGN = {  # modality: (features d, context windows, hidden width h)
    "E1": (128, 4, 512),
    "E2": (55, 0, 256),
    "E3": (2381, 0, 512),
}


def time_embedding(t, dim=T_DIM):
    """Sinusoidal embedding of the integer noise level t (shape B) into dim features."""
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class Denoiser(nn.Module):
    """Mask-conditioned noise predictor eps_theta(x_t, t, x_obs, m, c[, context])."""

    def __init__(self, d, n_ctx, h, n_hidden=2):
        super().__init__()
        self.type_emb = nn.Embedding(N_TYPES, C_DIM)
        self.inp = nn.Linear(2 * d + n_ctx * 2 * d + T_DIM + C_DIM, h)
        self.hidden = nn.ModuleList(nn.Linear(h, h) for _ in range(n_hidden))
        self.out = nn.Linear(h, d)
        self.act = nn.SiLU()

    def forward(self, x_merged, m, t, c, ctx=None):
        # x_merged: noisy values on missing cells, acquired values on observed cells (B x d)
        parts = [x_merged, m] + ([ctx] if ctx is not None else []) + [time_embedding(t), self.type_emb(c)]
        z = self.act(self.inp(torch.cat(parts, dim=1)))
        for layer in self.hidden:
            z = z + self.act(layer(z))  # residual hidden layers
        return self.out(z)


if __name__ == "__main__":
    res = {}
    for m, (d, ctx, h) in DESIGN.items():
        net = Denoiser(d, ctx, h)
        res[m] = {"features_d": d, "context_windows": ctx, "hidden_width": h,
                  "input_width": net.inp.in_features,
                  "parameters": sum(p.numel() for p in net.parameters())}
    res["cap"] = 5_000_000
    res["all_under_cap"] = all(v["parameters"] <= 5_000_000 for k, v in res.items() if k.startswith("E"))
    open(sys.argv[1], "w").write(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
