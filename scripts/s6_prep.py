# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6, step 1: write the inputs of the published imputers for one modality and seed — (a) the S5 training
# evidence (the same mask pool, observed cells only) and (b) every masked test setting of S5 — and prove that each
# test mask is bit-identical to the one S5 used, by comparing its SHA-256 with the S5 evidence ledger.
# Usage: python3 -I s6_prep.py <src_dir> <proc_dir> <runs_dir> <out_dir> <E1|E2|E3> <seed>
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
import s6_common as c  # noqa: E402

src, proc, runs, outd, MOD, SEED = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5], int(sys.argv[6])
T0 = time.time()
ns = c.setup(src, proc, runs, MOD, SEED)
out = outd / MOD / f"seed{SEED}" / "inputs"
out.mkdir(parents=True, exist_ok=True)
man = {"modality": MOD, "seed": SEED, "d": int(ns.X.shape[1]), "n_fit": int(len(ns.fit)), "n_test": int(len(ns.test))}
if not (out / "train.npz").exists():
    pool = ns.mask_pool(ns.CFG["pool"], np.random.default_rng([SEED, 1]))
    Z = np.concatenate([p[0] for p in pool])
    M = np.concatenate([p[1] & ns.NAT[ns.fit] for p in pool])              # learn from acquired, observed cells
    rows = np.tile(ns.fit, len(pool))
    np.savez(out / "train.npz", z=Z, m=M, rows=rows)
    man["train"] = {"pool_sets": len(pool), "rows": int(len(Z)), "observed_share": float(M.mean()),
                    "z_sha256": c.sha(Z), "m_sha256": c.sha(M)}
np.savez(out / "scaling.npz", mu=ns.mu, sd=ns.sd, z_test_full=ns.zf(ns.X[ns.test]), nat_test=ns.NAT[ns.test])
np.savez(out / "test_index.npz", rows=ns.test, inc=ns.D["inc"][ns.test] if "inc" in ns.D else ns.test,
         win=ns.D["win"][ns.test] if "win" in ns.D else np.zeros(len(ns.test), dtype=np.int64))
ref = c.s5_mask_hashes(ns)
man["settings"] = {}
for si, (fam, rate) in enumerate(ns.SETTINGS):
    key = ns.keys[si]
    xt, obs, tam, ty = ns.apply(fam, ns.test, rate, np.random.default_rng([SEED, si, 0]))
    h = c.sha(obs)
    np.savez(out / f"{key}.npz", xz=ns.zf(xt), obs=obs, scored=~obs & ns.NAT[ns.test], type_id=ty)
    man["settings"][key] = {"family": ns.fname(fam), "rate": rate, "mask_sha256": h, "s5_mask_sha256": ref.get(key),
                            "identical_to_s5": h == ref.get(key), "missing_share": float((~obs & ns.NAT[ns.test]).sum() / ns.NAT[ns.test].sum())}
man["all_masks_identical_to_s5"] = all(v["identical_to_s5"] for v in man["settings"].values())
man["seconds"] = round(time.time() - T0, 1)
old = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
(out / "manifest.json").write_text(json.dumps({**old, **man}, indent=1))
print(MOD, SEED, "settings", len(man["settings"]), "identical to S5:", man["all_masks_identical_to_s5"], f"{man['seconds']}s", flush=True)
