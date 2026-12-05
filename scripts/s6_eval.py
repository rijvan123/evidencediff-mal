# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6, step 3: evaluate the K = 10 reconstructions of a published imputer on every test setting with the S5
# metrics (point error of the median, CRPS, raw 90% coverage, per-unit sums for the bootstrap, downstream metrics on
# the fixed S5 detectors, finding stability and false-insertion rate), and write each reconstruction set to the
# evidence ledger, labelled "inferred". Output files mirror the S5 result files, one per method and setting.
# Usage: python3 -I s6_eval.py <src_dir> <proc_dir> <runs_dir> <runs_s6_dir> <E1|E2|E3> <seed> <GAIN|MIWAE|CSDI>
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
import s6_common as c  # noqa: E402

src, proc, runs, r6, MOD, SEED, METH = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], int(sys.argv[6]), sys.argv[7]
NAME = f"{METH} (original code)"
UPSTREAM = {"GAIN": ("https://github.com/jsyoon0823/GAIN", "ed53e6d0be14a8d4ce35eff46449d4047bcb483e", "third_party/gain/gain_s6.py"),
            "MIWAE": ("https://github.com/pamattei/miwae", "6e9d12c83907fff3d8a23fa7694b06a66c8d6163", "third_party/miwae/miwae_torch.py"),
            "CSDI": ("https://github.com/ermongroup/CSDI", "7f24a436f08d98853a6b43d4f7f04e5a65ecdf27", "third_party/csdi/main_model.py")}[METH]
here = Path(sys.argv[0]).resolve().parent
code_sha = hashlib.sha256((here / UPSTREAM[2]).read_bytes()).hexdigest()
ns = c.setup(src, proc, runs, MOD, SEED)
sys.path.insert(0, src)
from evidencediff_mal.ledger import Ledger  # noqa: E402
imp = r6 / MOD / f"seed{SEED}" / f"imp_{METH}"
inp = r6 / MOD / f"seed{SEED}" / "inputs"
out = runs / MOD / "repro" / f"seed{SEED}" / "results"
out.mkdir(parents=True, exist_ok=True)
info = json.loads((imp / "info.json").read_text())
dsm = c.Downstream(ns)
ledger = Ledger(out.parent / "ledger.jsonl", Path(proc).parent / "secret" / "ledger_ed25519.pem",
                study=f"EvidenceDiff-Mal S6 {MOD} {METH} seed {SEED}")
slug = METH.lower()
done = 0
for si, key in enumerate(ns.keys):
    f_imp = imp / f"{key}.npy"
    f_out = out / f"{key}__{slug}.json"
    if not f_imp.exists() or f_out.exists():
        continue
    t = time.time()
    s = np.load(inp / f"{key}.npz")
    xz, obs, scored = s["xz"], s["obs"], s["scored"]
    Z = ns.zf(ns.X[ns.test])
    smp = np.load(f_imp)
    r, arrays, smp_m = c.evaluate_samples(ns, dsm, smp, xz, obs, Z, scored)
    r["seconds_eval"] = round(time.time() - t, 2)
    ledger.append("reconstruct", evidence=f"{MOD}/test/{key}", records=int(len(ns.test)), label="inferred", method=NAME,
                  upstream=UPSTREAM[0], upstream_commit=UPSTREAM[1], code_sha256=code_sha, samples_sha256=c.sha(smp_m),
                  mask_sha256=c.sha(obs), seed=SEED, K=int(smp_m.shape[0]))
    np.savez_compressed(out / f"{key}__{slug}.npz", **{f"{NAME}|{k}": v for k, v in arrays.items()})
    f_out.write_text(json.dumps({"family": ns.fname(ns.SETTINGS[si][0]), "rate": ns.SETTINGS[si][1], NAME: r,
                                 "method_info": info}, indent=1, default=float))
    done += 1
ledger.close_batch()
print(f"{MOD} s{SEED} {METH}: evaluated {done} settings", flush=True)
