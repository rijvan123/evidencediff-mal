# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: calibration-set check of the discrete-support output layer. For each modality, the seed-0
# EvidenceDiff-Mal model reconstructs the calibration rows under MCAR 50% and the primary anti-forensic mask at 50%;
# point error and CRPS are compared with and without projecting sampled values of finite-support features (at most
# 20 distinct model-fitting values) onto the nearest training value. Rule fixed before the test results are read
# again: the layer is used for a modality only if it lowers calibration CRPS by at least 10% under both masks.
# Only calibration data are used; observed cells are never changed.
# Usage: python3 -I s5_support_check.py <src_dir> <proc_dir> <runs_dir>
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, evaluate as ev, masks, models  # noqa: E402

proc, runs = Path(sys.argv[2]), Path(sys.argv[3])
CFG = {"E1": dict(h=512, n_ctx=4), "E2": dict(h=256, n_ctx=0), "E3": dict(h=512, n_ctx=0)}
AF = {"E1": ("T1685.005", {}), "E2": ("T1014", {"variant": "missing"}), "E3": ("T1027.002", {"variant": "missing"})}
MAXU, RULE = 20, 0.10
res = {"maxu": MAXU, "rule": f"apply if calibration CRPS falls by >= {int(100 * RULE)}% under both masks", "modalities": {}}
for MOD in ("E1", "E2", "E3"):
    D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
    X, mu, sd, NAT = D["X"], D["mu"], D["sd"], D["native"]
    zf = lambda a: ((a - mu) / sd).astype(np.float32)
    lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    fit, cal = SP["fit"], SP["cal"]
    P = models.EvidenceDiff(X.shape[1], n_ctx=CFG[MOD]["n_ctx"], h=CFG[MOD]["h"], seed=0, lo=lo_z, hi=hi_z)
    P.load(runs / MOD / "main" / "seed0" / "models" / "P.pt")
    knn = pickle.load(open(runs / MOD / "main" / "seed0" / "models" / "classical.pkl", "rb"))["knn"]
    sup = models.support_of(zf(X[fit]), MAXU)
    nb = models.neighbours(D["inc"][cal]) if CFG[MOD]["n_ctx"] > 0 else None
    fx = dict(fixed=~NAT[cal], x_fixed=zf(X[cal])) if MOD == "E1" else {}
    r_mod = {"features": int(X.shape[1]), "finite_support_features": len(sup), "settings": {}}
    gains = []
    for fam, kw in (("mcar_cell", {}), AF[MOD]):
        rng = np.random.default_rng([0, 5])
        xt, obs, tam, ty = masks.make(MOD, fam, X[cal], 0.5, rng, data.spec_of(D, cal), **kw)[:4]
        Z, sc = zf(X[cal]), ~obs & NAT[cal]
        raw = P.sample(zf(xt), obs, np.full(len(cal), ty), K=10, S=50, nb=nb, seed=3, **fx)
        prj = models.merge(models.project_support(raw, sup), zf(xt), obs)
        if MOD == "E1":                                   # channels never acquired keep their known zero value
            prj = np.where(NAT[cal][None], prj, Z[None])
        kn = knn.sample(zf(xt), obs, K=1)
        st = {}
        for lab, s in (("raw", raw), ("projected", prj), ("kNN", kn)):
            st[lab] = {**{k: float(v) for k, v in ev.point_errors(np.median(s, 0), Z, sc).items()}, "crps": float(ev.crps(s, Z, sc))}
        gain = 1 - st["projected"]["crps"] / st["raw"]["crps"]
        gains.append(gain)
        st["crps_reduction"] = float(gain)
        r_mod["settings"][f"{fam}{'/' + kw['variant'] if kw else ''}@0.5"] = st
        print(MOD, fam, {k: (round(v['nrmse'], 3), round(v['crps'], 3)) for k, v in st.items() if isinstance(v, dict)}, f"CRPS -{100 * gain:.1f}%", flush=True)
    r_mod["apply"] = bool(min(gains) >= RULE)
    res["modalities"][MOD] = r_mod
    print(MOD, "finite-support features", len(sup), "of", X.shape[1], "-> apply:", r_mod["apply"], flush=True)
(runs / "aggregate").mkdir(parents=True, exist_ok=True)
(runs / "aggregate" / "support_check.json").write_text(json.dumps(res, indent=1))
