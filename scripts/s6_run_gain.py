# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: run GAIN from its original code (third_party/gain/gain_s6.py) on the S5 training evidence of one
# modality and seed, then impute every S5 test setting with K = 10 draws. Runs in a separate Python environment
# with TensorFlow (tensorflow.compat.v1), because the original code is written for the TensorFlow 1 graph API.
# Usage: <tf-python> -I s6_run_gain.py <inputs_dir> <out_dir> <seed> [iterations] [threads]
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent / "third_party" / "gain"))
from gain_s6 import gain  # noqa: E402

inp, out, SEED = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
THREADS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
out.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[GAIN s{SEED} {time.strftime('%H:%M:%S')}]", *a, flush=True)
if (out / "info.json").exists():
    log("done already")
    sys.exit(0)
sc = np.load(inp / "scaling.npz")
mu, sd = sc["mu"].astype(np.float64), sc["sd"].astype(np.float64)
tr = np.load(inp / "train.npz")
Xtr = np.where(tr["m"], tr["z"] * sd + mu, np.nan)                    # evidence representation (Methods), NaN = missing
keys = sorted(p.stem for p in inp.glob("[0-9][0-9]_*.npz"))
nat = sc["nat_test"]
tests = []
for k in keys:                                                         # never-acquired E1 cells are not evidence: they
    s = np.load(inp / f"{k}.npz")                                      # are missing here and clamped in the evaluation
    tests.append(np.where(s["obs"] & nat, s["xz"] * sd + mu, np.nan))
params = {"batch_size": 128, "hint_rate": 0.9, "alpha": 100, "iterations": ITERS, "threads": THREADS}   # upstream defaults
outs, info = gain(Xtr, params, tests, n_draws=10, seed=SEED, log=log)
for k, o in zip(keys, outs):
    np.save(out / f"{k}.npy", ((o - mu) / sd).astype(np.float32))      # back to the z-scale used by the evaluation
info.update({"train_rows": int(len(Xtr)), "observed_share": float(tr["m"].mean()), "settings": len(keys)})
(out / "info.json").write_text(json.dumps(info, indent=1))
log("trained and imputed", info["train_s"], "s;", len(keys), "settings")
