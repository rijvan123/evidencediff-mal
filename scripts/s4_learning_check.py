# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: learning check. Does the mask-conditioned denoiser learn on the CPU budget? It is trained on the full
# training period of one modality for a fixed wall-clock budget, with the same mixed training masks as the dry
# run, and its MCAR-50% reconstruction error on a fixed test sample is printed after every block of epochs next to
# the mean and kNN imputers. One seed; a check of the implementation, not a result.
# Usage: python3 -I s4_learning_check.py <src_dir> <proc_dir> <E1|E2|E3> <budget_s> <out_json> [batch]
import json
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, evaluate as ev, masks, models  # noqa: E402

proc, MOD, budget, out = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
BATCH = int(sys.argv[6]) if len(sys.argv) > 6 else 512
rng = np.random.default_rng(7)
D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
X, mu, sd = D["X"], D["mu"], D["sd"]
zf = lambda a: ((a - mu) / sd).astype(np.float32)
tr = np.where(D["train"])[0]
te_all = np.where(D["test"])[0]
te = np.sort(rng.choice(te_all, min(2000, len(te_all)), replace=False)) if MOD != "E1" else te_all[:2000]
FAMS = {"E1": masks.GENERIC + ["mcar_window"] + masks.E1_TECHNIQUES,
        "E2": masks.GENERIC + [(t, v) for t in masks.E2_TECHNIQUES for v in ("tamper", "missing")],
        "E3": ["mcar_cell", "mcar_group", "mnar_group", "mar_group"] + [(t, v) for t in masks.E3_TECHNIQUES for v in ("tamper", "missing")]}[MOD]


def apply(fam, rows, rate):
    name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
    return masks.make(MOD, name, X[rows], rate, rng, data.spec_of(D, rows), **kw)


def epoch_masks(rows):
    xt, obs = X[rows].copy(), np.ones((len(rows), X.shape[1]), dtype=bool)
    typ = np.zeros(len(rows), dtype=np.int64)
    units = [np.where(D["inc"][rows] == k)[0] for k in np.unique(D["inc"][rows])] if MOD == "E1" else \
        np.array_split(rng.permutation(len(rows)), max(1, len(rows) // 256))
    for u in units:
        x_, o_, _, ty = apply(FAMS[rng.integers(len(FAMS))], rows[u], rng.uniform(0.1, 0.9))
        xt[u], obs[u], typ[u] = x_, o_, ty
    return zf(xt), obs, typ


d = X.shape[1]
h = {"E1": 512, "E2": 256, "E3": 512}[MOD]
lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
P = models.EvidenceDiff(d, n_ctx=4 if MOD == "E1" else 0, h=h, seed=0, lo=lo_z, hi=hi_z)
dae = models.DAE(d, h=h, seed=0)
nb_tr = models.neighbours(D["inc"][tr]) if MOD == "E1" else None
nb_te = models.neighbours(D["inc"][te]) if MOD == "E1" else None
xt, obs, _, ty = apply("mcar_cell", te, 0.5)
scored = ~obs & D["native"][te]
Zte, xin = zf(X[te]), zf(xt)
base = {}
for k in ("mean", "knn"):
    smp = models.Classical(k, seed=0).fit(zf(X[tr])).sample(xin, obs, K=1)
    base[k] = ev.point_errors(smp[0], Zte, scored)["nrmse"]
log = {"modality": MOD, "batch": BATCH, "train_rows": int(len(tr)), "test_rows": int(len(te)), "baselines_nrmse": base, "curve": []}
t0, ep = time.time(), 0
Ztr = zf(X[tr])
while time.time() - t0 < budget:
    for _ in range(5):
        xin_tr, o_tr, typ_tr = epoch_masks(tr)
        P.train_epoch(Ztr, xin_tr, o_tr, D["native"][tr], typ_tr, nb=nb_tr, batch=BATCH)
        dae.train_epoch(Ztr, xin_tr, o_tr, D["native"][tr], batch=BATCH)
        ep += 1
    smp = P.sample(xin, obs, np.full(len(te), ty), K=10, S=50, nb=nb_te, seed=1)
    smp_d = dae.sample(xin, obs, K=10, seed=1)
    r = {"epoch": ep, "seconds": round(time.time() - t0, 1),
         "evidencediff_nrmse": ev.point_errors(ev.summary(smp)[0], Zte, scored)["nrmse"], "evidencediff_crps": ev.crps(smp, Zte, scored),
         "dae_nrmse": ev.point_errors(ev.summary(smp_d)[0], Zte, scored)["nrmse"]}
    log["curve"].append(r)
    print(r, "| mean", round(base["mean"], 3), "kNN", round(base["knn"], 3), flush=True)
json.dump(log, open(out, "w"), indent=1)
