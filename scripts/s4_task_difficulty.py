# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: how hard is each downstream task on complete evidence (the oracle row), under the temporal split?
# A saturated task cannot show degradation or recovery, so S5 must choose tasks with headroom. One seed, full
# training and test periods; E2 also at a 1% malicious base rate (TPR at FPR = 1% and 0.1%).
# Usage: python3 -I s4_task_difficulty.py <src_dir> <proc_dir> <out_json>
import json
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, downstream as ds  # noqa: E402

proc, out = sys.argv[2], sys.argv[3]
rng = np.random.default_rng(3)
res = {}
D = data.load_e2(proc)
tr, te = D["train"], D["test"]
det = ds.E2Detector(seed=0).fit(D["X"][tr], D["y"][tr])
s = det.proba(D["X"][te])
res["E2 detection (natural mix)"] = ds.E2Detector.metrics(D["y"][te], s)
ben, mal = np.where(D["y"][te] == 0)[0], np.where(D["y"][te] == 1)[0]
pick = np.concatenate([ben, rng.choice(mal, int(len(ben) * 0.01 / 0.99), replace=False)])
res["E2 detection (1% malicious stream)"] = {**ds.E2Detector.metrics(D["y"][te][pick], s[pick]),
                                             "tpr_at_fpr_0.1pct": ds.tpr_at_fpr(D["y"][te][pick], s[pick], 0.001), "n": int(len(pick))}
for task in ("category", "family"):
    m = ds._lgbm(0)
    mtr, mte = tr & (D["y"] == 1), te & (D["y"] == 1)
    m.fit(D["X"][mtr], D[task][mtr])
    pred = m.predict(D["X"][mte])
    res[f"E2 {task} attribution (malicious records)"] = {"macro_f1": float(f1_score(D[task][mte], pred, average="macro")),
                                                         "accuracy": float((pred == D[task][mte]).mean()),
                                                         "classes_train": int(len(np.unique(D[task][mtr]))), "classes_test": int(len(np.unique(D[task][mte])))}
D = data.load_e1(proc)
det = ds.E1Detector(D["tactics"], seed=0).fit(D["X"][D["train"]], D["Y_inc"][D["inc"][D["train"]]])
u, Sinc = ds.E1Detector.incident_scores(det.proba(D["X"][D["test"]]), D["inc"][D["test"]])
lab = D["has_label"][u]
res["E1 tactic attribution (incident level)"] = {**ds.E1Detector.metrics(D["Y_inc"][u][lab], Sinc[lab]), "test_incidents": int(lab.sum())}
D = data.load_e3(proc)
z = lambda a: (a - D["mu"]) / D["sd"]
c_tr, c_te = D["train"] & D["closed"], D["test"] & D["closed"]
det = ds.E3Detector().fit(z(D["X"][c_tr]), D["family"][c_tr])
res["E3 family attribution (closed set)"] = {**det.metrics(D["family"][c_te], det.proba(z(D["X"][c_te]))), "test_files": int(c_te.sum()),
                                             "families": int(len(np.unique(D["family"][c_tr])))}
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
