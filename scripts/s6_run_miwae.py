# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: run MIWAE from the authors' notebook code (third_party/miwae/miwae_torch.py) on the S5 training evidence
# of one modality and seed (standardised, zero-imputed, observed cells in the bound), then draw K = 10 multiple
# imputations per test record by sampling importance resampling with L = 1,000 importance samples.
# Usage: python3 -I s6_run_miwae.py <inputs_dir> <out_dir> <seed> <epochs> [L]
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent / "third_party" / "miwae"))
from miwae_torch import MIWAE  # noqa: E402

torch.set_num_threads(int(os.environ.get("EDM_THREADS", "2")))
inp, out, SEED, EPOCHS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
L = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
out.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[MIWAE s{SEED} {time.strftime('%H:%M:%S')}]", *a, flush=True)
if (out / "info.json").exists():
    log("done already")
    sys.exit(0)
tr = np.load(inp / "train.npz")
mask_tr = tr["m"]
xhat_0 = np.where(mask_tr, tr["z"], 0.0).astype(np.float32)          # notebook: standardised data, zero-imputed
p = xhat_0.shape[1]
model = MIWAE(p, h=128, d=10, K=20, lr=1e-3, seed=SEED)
t0 = time.time()
model.train_epochs(xhat_0, mask_tr.astype(np.float32), EPOCHS, bs=64, log=log)
train_s = time.time() - t0
nat = np.load(inp / "scaling.npz")["nat_test"]
keys = sorted(q.stem for q in inp.glob("[0-9][0-9]_*.npz"))
chunk = max(1, int(2.0e7 // (L * 3 * p)))                             # bounds the decoder output held in memory
t1 = time.time()
for k in keys:
    s = np.load(inp / f"{k}.npz")
    m = (s["obs"] & nat).astype(np.float32)
    x0 = np.where(m > 0, s["xz"], 0.0).astype(np.float32)
    outk = np.empty((10,) + x0.shape, dtype=np.float32)
    for b in range(0, len(x0), chunk):
        outk[:, b:b + chunk] = model.miwae_impute_multiple(torch.from_numpy(x0[b:b + chunk]), torch.from_numpy(m[b:b + chunk]),
                                                           L=L, num_samples=10).numpy()
    np.save(out / f"{k}.npy", outk)
info = {"train_s": round(train_s, 1), "impute_s": round(time.time() - t1, 1), "epochs": EPOCHS, "batch_size": 64, "K_train": 20,
        "L_impute": L, "latent_d": 10, "hidden": 128, "n_params": model.n_params(), "train_rows": int(len(xhat_0)),
        "steps": int(EPOCHS * round(len(xhat_0) / 64)), "settings": len(keys)}
(out / "info.json").write_text(json.dumps(info, indent=1))
log("trained", info["train_s"], "s; imputed", len(keys), "settings in", info["impute_s"], "s")
