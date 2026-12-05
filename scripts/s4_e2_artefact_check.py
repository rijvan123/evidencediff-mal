# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: is perfect E2 detection a capture artefact? Benign and malicious memory snapshots may come from different
# system configurations. A detector restricted to configuration-type features (service, driver, callback and module
# counts) that say nothing about malicious behaviour is trained and tested on the temporal split; if it also separates
# the classes, detection on D2 reflects the capture environment and is not a credible downstream task.
# Usage: python3 -I s4_e2_artefact_check.py <src_dir> <proc_dir> <out_json>
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, downstream as ds  # noqa: E402

D = data.load_e2(sys.argv[2])
f = np.array(D["features"])
groups = {"configuration (svcscan, callbacks, modules)": np.isin(D["groups"], ["svcscan", "callbacks", "modules"]),
          "process and handle counts (pslist, handles)": np.isin(D["groups"], ["pslist", "handles"]),
          "injection and hiding indicators (malfind, ldrmodules, psxview)": np.isin(D["groups"], ["malfind", "ldrmodules", "psxview"]),
          "all 55 features": np.ones(len(f), dtype=bool)}
res = {}
for name, sel in groups.items():
    det = ds.E2Detector(seed=0).fit(D["X"][D["train"]][:, sel], D["y"][D["train"]])
    s = det.proba(D["X"][D["test"]][:, sel])
    res[name] = {"features": int(sel.sum()), **ds.E2Detector.metrics(D["y"][D["test"]], s)}
# single features that separate the classes on their own (test ROC-AUC of the raw value, either direction)
from sklearn.metrics import roc_auc_score  # noqa: E402
single = []
for j, name in enumerate(f):
    a = roc_auc_score(D["y"][D["test"]], D["X"][D["test"], j])
    single.append((name, max(a, 1 - a)))
single.sort(key=lambda x: -x[1])
res["best single features (test ROC-AUC, either direction)"] = [[n, round(a, 4)] for n, a in single[:8]]
json.dump(res, open(sys.argv[3], "w"), indent=1)
for k, v in res.items():
    print(k, v)
